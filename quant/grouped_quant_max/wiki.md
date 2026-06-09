# GroupedQuantMax算子详细设计说明书（模板）

<center><strong>修订记录</strong></center>

<div>

|    日期    | 修订版本 |               修改描述               |      作者      |
| :--------: | :------: | :----------------------------------: | :------------: |
| yyyy-mm-dd |   1.1   | 新增xx特性（增量修改处需与特性关联） |   姓名/工号   |

</div>

> 文档说明：本文档为详细设计，撰写责任人：算子MDE。

# 1 关联需求

# 2 接口实现设计

## 2.1 PTA接口实现

**函数原型**

```
npu_quant_max(Tensor x, Tensor scale, *, str round_mode="rint", int dst_dtype=291, Tensor? group_list=None) -> (Tensor, Tensor)
```

**参数说明**

- **x**（`Tensor`）：必选参数，表示待计算的输入。数据类型支持`float32`、`bfloat16`和`float16`。当 group_list 不为None时，仅支持输入为2D/3D的Tensor，其他情況为1~8维。数据格式要求为ND，支持非连续Tensor和空Tensor。
- **scale**（`Tensor`）：必选参数，表示量化缩放因子，数据类型为`float32`。仅支持1维Tensor，当group_list 不为None时，shape为(num_groups,)，其他情况固定为(1,)。
- *****：代表其之前的变量是位置相关，必须按照顺序输入；之后的变量是可选参数，位置无关，需要使用键值对赋值，不赋值会使用默认值。
- **round_mode**（`string`）：可选参数，表示舍入模式。支持的取值："rint"、"round"、"hybrid"。
- **dst_dtype**（`int`）：可选参数，表示指定输出y的数据类型对应的枚举值，数据类型为`int64`，默认值为torch.float8_e5m2，支持取值为torch_npu.hifloat8、torch.float8_e5m2、torch.float8_e4m3fn。
- **group_list**（`Tensor`）：可选参数，表示量化分组的起始索引，沿x dim-0 的累计切割端点（单调递增），group_list[g] 为前 g+1 组在x dim-0 上的累计大小。数据类型为`int64`，默认值为`None`，仅支持1维Tensor，shape为(num_groups,)。

**返回值说明**

- **y**（`Tensor`）：表示量化后的输出，数据类型由dst_dtype指定, shape与输入x相同。数据类型为`hifloat8`、`float8_e5m2`、`float8_e4m3fn`。
- **amax**（`Tensor`）：表示输入x的绝对值最大值，数据类型与x保持一致。仅支持1维Tensor，当group_list 不为None时，shape为(num_groups,)，其他情况固定为(1,)。

**实现逻辑**

- 在已有npu_quant_max接口上判断可选参数group_list（Tensor，int64）是否存在，不存在走aclnnQuantMax；
- 不存在走aclnnGroupedQuantMax；


## 2.2 aclnn接口实现

> ```Cpp
> aclnnStatus aclnnGroupedQuantMaxGetWorkspaceSize(
>   const aclTensor  *x,
>   const aclTensor  *scale,
>   const aclTensor  *groupList, 
>   const char       *roundMode,
>   int64_t           dstType,
>   aclTensor        *y,
>   aclTensor        *amax,
>   uint64_t         *workspaceSize,
>   aclOpExecutor    **executor)
> ```

> | 参数名        | 输入/输出 | 描述                                            | 使用说明                                                                                                                                               | 数据类型                             | 数据格式 | 维度(shape) | 非连续Tensor |
| :------------ | :-------- | :---------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------- | :------- | :---------- | :----------- |
| x             | 输入      | 待量化的输入张量，公式中的x。                   | 支持空Tensor。                                                                                                                                         | FLOAT16、BFLOAT16、FLOAT32           | ND       | 2-3         | √           |
| scale         | 输入      | 量化缩放因子，对应公式中scale。                 | 不支持空Tensor。<br /> 当groupList不为空时，shape固定为[num_groups] 。                                                                                 | FLOAT32                              | ND       | 1           | √           |
| groupList     | 输入      | 表示输入x在0轴上每个group的偏移（cumsum模式）。 | 不支持空Tensor<br /> 表示量化分组的起始索引，要求大于等于0，且非递减，并且最后一个数需要与x的0轴大小相等。<br />shape为[num_groups]，取值范围为1-384。 | INT64                                | ND       | 1           | √           |
| roundMode     | 输入      | 舍入模式。                                      | 支持"rint"、"round"、"hybrid"。默认值为"rint"。                                                                                                        | INT64                                | -        | -           | -            |
| dstType       | 输入      | 指定输出量化数据类型。                          | 取值范围为{34, 35, 36}。   34=HIFLOAT8，35=FLOAT8_E5M2，36=FLOAT8_E4M3。                                                                               | INT64                                | -        | -           | -            |
| y             | 输出      | 量化后的输出张量，对应公式中y。                 | 数据类型由dstType决定。<br />shape与x一致。                                                                                                            | FLOAT8_E5M2、FLOAT8_E4M3FN、HIFLOAT8 | ND       | 2-3         | √           |
| amax          | 输出      | x绝对值的最大值，对应公式中amax。               | 数据类型需与x一致。<br />当groupList不为空时，shape固定为[num_groups]；其他情况shape固定为[1]。                                                        | FLOAT16、BFLOAT16、FLOAT32           | ND       | 1           | x            |
| workspaceSize | 输出      | 返回需要在Device侧申请的workspace大小。         | -                                                                                                                                                      | -                                    | -        | -           | -            |
| executor      | 输出      | 返回op执行器，包含算子计算流程。                | -                                                                                                                                                      | -                                    | -        | -           | -            |
> 
> 

**返回码说明**

- 返回ACLNN_SUCCESS（状态码0）表示接口调用成功。
- 返回161001（ACLNN_ERR_PARAM_NULLPTR）：如果传入参数是必选输入、输出或者必选属性，且是空指针。
- 返回161002（ACLNN_ERR_PARAM_INVALID）：
  - x、scale、groupList、y、amax 的数据类型不在支持的范围之内。
  - x、scale、groupList、y、amax 的shape不满足校验条件。
  - x、scale、groupList、y、amax 的维度不在支持的范围之内。
  - roundMode 不符合当前支持的值。
- 返回361001（ACLNN_ERR_PARAM_NULLPTR）：当前平台不在支持的平台范围内。

**本算子需要手写aclnn接口，处理空Tensor场景。**

**aclnn接口实现变更，需体现变化部分：**

## 2.3 算子信息库

> ```cpp
> static const std::vector<ge::DataType> INPUT_X_DATA_TYPE = {ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,
>                                                             ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
>                                                             ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16};
> 
> static const std::vector<ge::DataType> INPUT_SCALE_DATA_TYPE = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
>                                                                 ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
>                                                                 ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
> 
> static const std::vector<ge::DataType> INPUT_GROUP_LIST_DATA_TYPE = {ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
>                                                                      ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
>                                                                      ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};
> 
> static const std::vector<ge::DataType> OUTPUT_DATA_TYPE = {ge::DT_HIFLOAT8, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN,
>                                                            ge::DT_HIFLOAT8, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN,
>                                                            ge::DT_HIFLOAT8, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN};
> 
> static const std::vector<ge::Format> FORMAT = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
>                                                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
>                                                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
> class GroupedQuantMax : public OpDef {
> public:
>     explicit GroupedQuantMax(const char* name) : OpDef(name)
>     {
>         this->Input("x")
>             .ParamType(REQUIRED)
>             .DataType(INPUT_X_DATA_TYPE)
>             .Format(FORMAT)
>             .UnknownShapeFormat(FORMAT)
>             .AutoContiguous();
>         this->Input("scale")
>             .ParamType(REQUIRED)
>             .DataType(INPUT_SCALE_DATA_TYPE)
>             .Format(FORMAT)
>             .UnknownShapeFormat(FORMAT)
>             .AutoContiguous();
>         this->Input("group_list")
>             .ParamType(REQUIRED)
>             .DataType(INPUT_SCALE_DATA_TYPE)
>             .Format(FORMAT)
>             .UnknownShapeFormat(FORMAT)
>             .AutoContiguous();
> 
>         this->Output("y")
>             .ParamType(REQUIRED)
>             .DataType(OUTPUT_DATA_TYPE)
>             .Format(FORMAT)
>             .UnknownShapeFormat(FORMAT)
>             .AutoContiguous();
>         this->Output("amax")
>             .ParamType(REQUIRED)
>             .DataType(INPUT_X_DATA_TYPE)
>             .Format(FORMAT)
>             .UnknownShapeFormat(FORMAT)
>             .AutoContiguous();
>         this->Attr("round_mode").AttrType(OPTIONAL).String("rint");
>         this->Attr("dst_type").AttrType(OPTIONAL).Int(ge::DT_FLOAT8_E5M2);
> 
>         OpAICoreConfig aicoreConfig950;
>         aicoreConfig950.DynamicCompileStaticFlag(true)
>             .DynamicFormatFlag(false)
>             .DynamicRankSupportFlag(true)
>             .DynamicShapeSupportFlag(true)
>             .NeedCheckSupportFlag(false)
>             .PrecisionReduceFlag(false)
>             .ExtendCfgInfo("opFile.value", "grouped_quant_max");
>         this->AICore().AddConfig("ascend950", aicoreConfig950);
>     }
> };
> OP_ADD(GroupedQuantMax);
> ```

**算子原型**

> ```cpp
> REG_OP(GroupedQuantMax)
>     .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
>     .INPUT(scale, TensorType({DT_FLOAT}))
>     .INPUT(group_list, TensorType({DT_INT64}))
>     .OUTPUT(y, TensorType({DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
>     .OUTPUT(amax, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
>     .ATTR(round_mode, String, "rint")
>     .ATTR(dst_type, Int, DT_FLOAT8_E5M2)
>     .OP_END_FACTORY_REG(GroupedQuantMax)
> ```


## 2.4 图模式设计


# 3 总体设计

## 3.1 交付方式

> **章节说明**：算子的交付方式，包括交付内容/期望交付时间/代码仓与目录信息等。
> 
> | 类型         | 描述 | 备注                         |
| ------------ | ---- | ---------------------------- |
| 交付内容     |      | CANN包、torch_npu，Ascend950 |
| 代码承载     |      | ops-nn仓quant目录            |
| 期望交付时间 |      | 6.30 上库                    |
> 
> 

## 3.2 交付件汇总

| **序号** | **交付件**                   | **是否需要** | **涉及变动** | **备注**                 |
| -------- | ---------------------------- | ------------ | ------------ | ------------------------ |
| 01       | pta接口适配                  | 是           | 是           | 必选                     |
| 02       | pta接口文档                  | 是           | 是           | 必选                     |
| 03       | aclnn接口适配                | 是           | 是           | 必选，HCCL算子填写不涉及 |
| 04       | aclnn接口文档                | 是           | 是           | 必选，HCCL算子填写不涉及 |
| 05       | HCCL CANN接口适配            | 否           | 否           | HCCL算子必选             |
| 06       | HCCL CANN接口文档            | 否           | 否           |                          |
| 07       | GE图模式适配                 | 是           | 是           | 可选，GE入图必选         |
| 08       | AclGraph图模式适配           | 是           | 是           | 可选，AclGraph入图必选   |
| 09       | 算子原型                     | 是           | 是           | 可选，GE入图必选         |
| 10       | OpDef定义（信息库）          | 是           | 是           | 必选，HCCL算子填写不涉及 |
| 11       | 算子tiling函数               | 是           | 是           | 必选，HCCL算子填写不涉及 |
| 12       | 算子kernel实现               | 是           | 是           | 必选                     |
| 13       | 算子二进制配置               | 是           | 是           | 必选，HCCL算子填写不涉及 |
| 14       | 算子inferShape/inferDataType | 是           | 是           | 可选，GE入图必选         |
| 15       | 图融合pass                   | 否           | 否           | 可选                     |

## 3.3 TilingKey设计

新增编译期模板参数 `isGroup`（uint64_t, 0/1）纳入TilingKey编码，在kernel进行分支隔离：

```cpp
ASCENDC_TPL_ARGS_DECL(
    GroupedQuantMax, 
    ASCENDC_TPL_UINT_DECL(roundMode, 2, ASCENDC_TPL_UI_LIST, TPL_ROUND_MODE_ROUND, TPL_ROUND_MODE_RINT, TPL_ROUND_MODE_HYBRID));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(roundMode, ASCENDC_TPL_UI_LIST, TPL_ROUND_MODE_ROUND, TPL_ROUND_MODE_RINT, TPL_ROUND_MODE_HYBRID)));
} // namespace GroupedQuantMaxOp
```

| TilingKey值 | roundMode             | isGroup             | 含义                   |
| ----------- | --------------------- | ------------------- | ---------------------- |
|             | TPL_ROUND_MODE_RINT   | TPL_HAS_GROUP_LIST  | GroupedQuantMax rint   |
|             | TPL_ROUND_MODE_ROUND  | TPL_HAS_GROUP_LIST  | GroupedQuantMax round  |
|             | TPL_ROUND_MODE_HYBRID | TPL_HAS_GROUP_LIST  | GroupedQuantMax hybrid |

## 3.4 模板列表

> | 规格 | 应用场景 | 模板            | 核间切分 | 核内切分                   | 备注            |
| ---- | -------- | --------------- | -------- | -------------------------- | --------------- |
|      | 训练场景 | GroupedQuantMax | 均匀负载 | ub内一次能装载的最大数据量 | GroupedQuantMax |
> 
> 

## 3.5 代码结构设计

> | 目录                                                 | 内容                       | 变化点   |  | 标题        |
| ---------------------------------------------------- | -------------------------- | -------- | ------------ | --------------- |
| ../op_api/aclnn_grouped_quant_max.h                       | aclnn l2                   | 新增文件 |     | GroupedQuantMax |
| ../op_api/aclnn_grouped_quant_max.cpp                     | aclnn l2                   | 新增文件 |     | GroupedQuantMax |
| ../op_api/grouped_quant_max.h                             | aclnn l0                   | 新增文件 |     | GroupedQuantMax |
| ../op_api/grouped_quant_max.cpp                           | aclnn l0                   | 新增文件 |     | GroupedQuantMax |
| ../op_graph/grouped_quant_max_proto.h                        | 算子原型                   | 修改文件 |     | GroupedQuantMax |
| ../op_host/grouped_quant_max_def.cpp                         | 算子信息库                 | 修改文件 |     | GroupedQuantMax |
| ../op_host/grouped_quant_max_infershape.cpp                  | infershape逻辑             | 修改文件 |     | GroupedQuantMax |
| ../op_host/arch35/grouped_quant_max_tiling_arch35.h          | TilingData结构体（Host）   | 修改文件 |     | GroupedQuantMax |
| ../op_host/arch35/grouped_quant_max_tiling_arch35.cpp        | Tiling逻辑                 | 修改文件 |     | GroupedQuantMax |
| ../op_kernel/arch35/grouped_quant_max_common.h               | Kernel公共定义             | 修改文件 |     | GroupedQuantMax |
| ../op_kernel/arch35/grouped_quant_max_regbase.h      | Kernel实现逻辑             | 新增文件 |     | GroupedQuantMax |
| ../op_kernel/arch35/grouped_quant_max_struct.h               | Kernel结构体定义           | 修改文件 |     | GroupedQuantMax |
| ../op_kernel/arch35/grouped_quant_max_tiling_data.h          | TilingData结构体（Kernel） | 修改文件 |     | GroupedQuantMax |
| ../op_kernel/grouped_quant_max.cpp                           | Kernel主入口               | 修改文件 |     | GroupedQuantMax |
| ../tests/ut/op_api/arch35/test_grouped_quant_max.cpp         | aclnn UT                   | 修改文件 |     | GroupedQuantMax |
| ../tests/ut/op_host/arch35/test_grouped_quant_max_tiling.cpp | Tiling UT                  | 修改文件 |     | GroupedQuantMax |
| ../tests/ut/op_host/test_grouped_quant_max_infershape.cpp    | InferShape UT              | 修改文件 |     | GroupedQuantMax |
| ../tests/ut/op_kernel/arch35/test_grouped_quant_max.cpp      | Kernel UT                  | 修改文件 |     | GroupedQuantMax |
> 
> 

# 4 模板设计

## 4.1 计算模板

### 4.1.1 计算流程图

**算子功能：**根据输入的scale对输入x进行分组量化，并分组计算输入x的绝对值的最大值amax。

**算法原理：**

$group\_list$ 沿 dim-0 将 $x$ 切分为 num_groups 组，$group\_list[g]$ 为前 $g+1$ 组在 dim-0 上的累计大小（单调递增，$group\_list[-1]=x.shape[0]$）。对每个group（g = 0, 1, ..., num_groups - 1）:

$$
x\_g = x[group\_list[g-1] : group\_list[g], ...]
$$

$$
y = \text{Cast}(x\_g \times scale[g], \text{dst\_type}, \text{round\_mode})
$$

$$
amax[g] = \max(|x\_g|)
$$

其中，$x$ 表示输入张量，$x\_g$ 表示输入张量的第g组数据，g=0 时下界为0，$scales$ 表示量化缩放因子，$amax[g]$ 为输入张量对应group组绝对值的最大值，$\text{dst\_type}$指定输出类型，$\text{round\_mode}$指定舍入模式。

**计算流程：**

![alt text](image.png)
1. **数据搬入**（指令：DataCopyPad）
   按照UB块大小，将数据x从GM搬到UB。
2. **计算过程**（指令：MicroAPI::LoadAlign, MicroAPI::Mul, MicroAPI::Abs, MicroAPI::Reduce, MicroAPI::Cast, MicroAPI::StoreAlign等，使用RegBase/VF）
   
   - 同一group组的x乘以对应的scale值，结果存放在UB中对应res中；
   - 同一group组的x先取绝对值，再reduceMax得到当前核计算的对应group的最大值，存放在Ub的max[num_groups]中；
3. **数据搬出**（指令：DataCopyPad）
   按照UB块大小，将数据y和max[num_groups]从UB搬到GM。
4. **全核同步**（指令：SyncAll）
   得到所有核共同维护的 max[usedcore, num_groups]。
   ![alt text](image-1.png)

5. **amax处理**
   
   - 所有核均分num_groups，搬运GM中的 coreGroupMax对应位置的group所有数据至UB中；
   - 对同一group的一组数执行ReduceMax操作；
   - 搬出最终amax数据至GM。

### 4.1.2 Tiling实现设计

#### 4.1.2.1 TilingData设计

> **章节说明**：此处为针对特定计算模板的TilingData，如多个模板共用一个TilingData，描述一次其他地方引用即可。

```
class GroupedQuantMaxTilingData {
public:
    int64_t coreNum;
    int64_t blockFactor;
    int64_t blockTailFactor;
    int64_t ubFactor;
    int64_t roundMode;
};
```

| 字段            | 类型     | 功能描述                 |
| --------------- | -------- | ------------------------ |
| coreNum         | uint32_t | 实际使用的核数           |
| blockFactor     | uint32_t | 头核需要处理的元素数量   |
| blockTailFactor | uint32_t | 尾核需要处理的元素数量   |
| ubFactor        | uint32_t | ub一次最多处理的元素数量 |
| roundMode       | string   | 舍入模式                 |

#### 4.1.2.2 核间tiling策略和数据地址偏移计算

输入分为2D/3D两种场景，分别对应group_list的不同场景：

![image](https://wiki.huawei.com/vision-file-storage/api/file/download/upload-v2/WIKI2026060811390801/45124866/72d842ecddbd4b91a7eae562e5ace8e7.png)
对于3D场景，先进行合轴处理，即：[E, H, W] -> [E, H*W]。具体核间tiling策略如下：

![image](https://wiki.huawei.com/vision-file-storage/api/file/download/upload-v2/WIKI2026060811390801/45124868/3d234a6121904683b065b5b69130feb0.png)

以2D场景[N, K]为例：
头核处理的元素blockFactor：$(N*K)/usedCore$，即为头核间的偏移offset；
尾核处理的元素blockTailFactor：$(N*K)\%usedCore$；
每个核在GM中的偏移计算：$coreIdx*(N*K)/usedCore$；
举例：某核coreIdx数据范围：[coreIdx*offset, (coreIdx+1)*offset)。

#### 4.1.2.3 核内tiling策略和数据地址偏移计算

核内tiling切分分为：一次性装入UB和分多次装入UB

![image](https://wiki.huawei.com/vision-file-storage/api/file/download/upload-v2/WIKI2026060811390801/45124869/439e5f8aaddf40a8b0fa7fb2c08b0b9d.png)

### 4.1.3 Buffer设计

#### 4.1.3.1 UB空间的分配

| UB        | Position | 块大小                            | BUF_NUM | 数据类型                | 总大小                             | 备注                          |
| --------- | -------- | --------------------------------- | ------- | ----------------------- | ---------------------------------- | ----------------------------- |
| xLocal    | VecIn    | ubFactor*sizeof(x)                | Db(2)   | FP16/BF16/FP32          | ubFactor*sizeof(x)*Db              | 输入buffer                    |
| yLocal    | VecOut   | ubFactor*sizeof(y)                | Db(2)   | FP8_E5M2/FP8_E4M3/HiFP8 | ubFactor*sizeof(y)*Db              | 输出buffer                    |
| scale     | Tbuf     | num_groups * sizeof(scale)        | 1       | FP32                    | num_groups * 4                     | 输入scale                     |
| groupList | Tbuf     | num_groups * sizeof(groupList)    | 1       | INT64                   | num_groups * sizeof(groupList)*8   | 输入groupList                 |
| max       | Tbuf     | num_groups*sizeof(FP32)           | 1       | FP32                    | num_groups*4                       | 每个核维护的对应的group的amax |
| GroupMax  | Tbuf     | (num_groups/coreNum)*sizeof(FP32) | 1       | FP32                    | (num_groups/coreNum)\*num_groups*4 | 所有group对应的amax汇总       |
| amax      | Tbuf     | num_groups*sizeof(FP32)           | 1       | FP32                    | num_groups*4                       | core0维护的最终amax输出       |

num_groups的范围为1-384。

#### 4.1.3.2 workspace的分配

| WorkSpace    | 块大小                     | BUF_NUM | 数据类型 | 大小          | 备注               |
| ------------ | -------------------------- | ------- | -------- | ------------- | ------------------ |
| coreGroupMax | usedcore\*num_groups\*fp32 | 1       | fp32     | 64*num_groups | 全核同步存放的数据 |
| ......       |                            |         |          |               |                    |

#### 4.1.3.3 L1\L0的分配

不涉及L1/L0空间分配，本算子为Vector算子，仅使用UB。

### 4.1.4 Kernel设计

**goupList的处理**

1. kernel中getValue获取详细的groupList的值；
2. 单核处理的数据在多个group内，以core1为例：
   
   1. 起始位置：coreIdx*offset；
   2. 终止位置：(coreIdx+1)*offset；
   
   - $grouplist[i]*K$ 第一次 > $coreIdx*offset$ 得到下标i；
     
     - 对应的group下标索引为i；
     - 头部在当前group的数据块大小为 $groupList[i]*K - (coreIdx-1)*offset$；
   - grouplist[j]*K 第一次 >= (coreIdx+1)*offset -》j；
     
     - 对应的group下标索引为j；
     - 尾部在当前group的大小：(coreIdx+1)*offset - groupList[j-1]*K
   - j-i>1：中间存在完整的group部分
     for(int m = i+1; m < j; m++)
     对应的group下标索引为m
     当前group的数据大小为 (groupList[m]-group[m-1])*K

**整体流程伪代码：**

```
Process()
    for GM->UB 搬运的次数
        CopyIn()
        Compute()
        CopyOut()
```

**Compute**

```
循环搬入VF：
	x Cast 为FP32；
	求x的绝对值；
	取最大值；
	计算y=xFP32 * scale；
	写出y与max
维护coreGroupMax
全核同步
写入core0的GroupMax
计算amax并搬出
```

### 4.1.5 异常场景设计

- **空Tensor**：x为空Tensor时，直接在host侧返回空Tensor输出，不下发kernel。
- **异常shape或数据类型异常**：在Tiling侧进行校验并返回错误码，不下发kernel。
- **参数越界**：roundMode不在{"rint"、"round"、"hybrid"}范围内，返回ACLNN_ERR_PARAM_INVALID。

### 4.1.6 支持确定性计算设计

本算子默认支持确定性计算。

### 4.1.7 精度分析及设计

- NaN 值在 amax 计算中跳过（不参与比较）；
- hifloat8 类型转换中，NaN 输入替换为 0 后再转换；
- amax 计算精度要求：FP32 精度，amax[g] 与逐元素 max(|x_group|) 的 FP32 参考结果误差不超过 1e-6（相对误差）
- 量化输出 y 的精度应与逐组调用 aclnnQuantMax 的结果一致（hifloat8 舍入行为一致）

### 4.1.8 性能分析及设计

| 优化策略      | 说明                                                       |
| ------------- | ---------------------------------------------------------- |
| Double Buffer | 输入xLocal使用DoubleBuffer，实现搬运和计算流水并行         |
| 参数模板化    | roundMode通过TilingKey在编译期隔离分支，避免运行时分支开销 |
| 对齐Padding   | 使用DataCopyPad处理非对齐尾块，确保32字节对齐访问          |
| 负载均衡      | 核间均匀切分策略，最小化头核与尾核的负载差异               |
| 核内均分UB    | 将数据均分到DoubleBuffer的两个Buf，最大化流水线并行效率    |

### 4.1.9 训推一致性设计

不涉及。本算子仅用于训练场景。

# 5 维测设计

- 接口测试：通过PTA接口 `torch_npu.npu_quant_max` 和 aclnn接口 `aclnnGroupedQuantMax` 进行功能验证。
- 精度测试：以Golden实现（numpy计算）作为标杆，对比NPU输出结果。
- 性能测试：暂未明确性能验收指标。

# 6 资料设计

- aclnn接口文档：`aclnnGroupedQuantMax` 接口使用说明。
- PTA接口文档：`torch_npu.npu_quant_max` 接口使用说明。
- 算子文档：`README.md` 算子介绍。
