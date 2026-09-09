# Tiling 变量含义表

> 算子：wts_arq
> 数据来源：tiling 源码变量提取（op_host/arch35/wts_arq_tiling.cpp）

| tiling_var | semantic_name | category | source | type | desc |
|------------|--------------|----------|--------|------|------|
| `w` | w_input | input_variable | 接口参数（INPUT_W_IDX=0, tiling.cpp:49） | tensor | 待量化权重输入，fp16/fp32；其 shape/rank/dtype 驱动 shapeLen、typeSize、isEmpty 等派生量 |
| `w_min` | w_min_input | input_variable | 接口参数（INPUT_W_MIN_IDX=1, tiling.cpp:50） | tensor | 量化下界，shape 与 w_max 相同；dims==1 的轴构成广播轴（tiling.cpp:121） |
| `w_max` | w_max_input | input_variable | 接口参数（INPUT_W_MAX_IDX=2, tiling.cpp:51） | tensor | 量化上界，shape 约束同 w_min |
| `num_bits` | num_bits_attr | input_variable | tiling.cpp:354-355（ATTR_NUM_BITS_IDX=0） | int | 量化位宽标量属性，缺省 8；tiling 校验必须 == 8（行359），不产生路径分叉 |
| `offset_flag` | offset_flag_attr | input_variable | tiling.cpp:356-357（ATTR_OFFSET_FLAG_IDX=1） | bool | 是否带 offset 标量属性，缺省 false；仅写入 tiling 字段（行396），不影响路径选择 |
| `wElems` | w_elem_count | internal_variable | tiling.cpp:304-315,533 | int | w 元素总数（含 0 维短路为 0，超 2^31 钳制）；isEmpty = (wElems == 0)，派生自 w shape |
| `shapeLen` | collapsed_rank | internal_variable | tiling.cpp:423,536 | int | DimensionCollapse 后的（未 padding）rank；<=4 选 RANK=4 模板（行538），5~8 选 RANK=8；派生自 w/w_min shape |
| `isEmpty` | is_empty_tensor | internal_variable | tiling.cpp:533 | bool | wElems == 0；空 tensor 路径 split/block 全零、blockNum=1（行437-446） |
| `isOneDim` | is_one_dim | internal_variable | tiling.cpp:424 | bool | shapeLen == 1；OneDim 走 128B 对齐（行425）且 ubFormer=perBufElems（行151-156），brcMode 恒为 NONE |
| `collapse.hasBroadcast` | has_broadcast_axis | internal_variable | tiling.cpp:139-141,468 | bool | collapse 后是否存在广播轴（w_min 某维==1 且 w 该维>1）；为 false 时 brcMode=NONE |
| `lastAxisNotBroadcast` | last_axis_not_broadcast | internal_variable | tiling.cpp:470 | bool | collapse.minStrides[last] != 0，即最内轴非广播（NLast 形态判定） |
| `hasOuterBroadcast` | has_outer_broadcast | internal_variable | tiling.cpp:471-477 | bool | 最内轴之外的轴中存在 stride==0 的广播轴 |
| `typeSize` | w_dtype_size | internal_variable | tiling.cpp:348 | int | w dtype 字节数：fp16→2，fp32→4；参与 T5 条件与对齐计算，派生自 w dtype |
| `dcacheHalf` | nddma_dcache_half | internal_variable | tiling.cpp:478 | int | Ops::Base::GetNddmaDcacheSize(context)/2，平台 NDDMA dcache 容量一半；T4 路径阈值（实现文件不在读取范围内，未溯源） |
| `split.axis` | ub_split_axis | internal_variable | tiling.cpp:147-185（UbSplitResult.axis） | int | UB 切分轴；schMode 条件 shapeLen - split.axis <= 5 使用（行490），派生自 collapse.dims 与 perBufElems |
| `perBufElems` | per_buf_elems | internal_variable | tiling.cpp:430-431 | int | 每 buffer 元素容量：(ubSize-4096)/bytesPerElem 后按 alignElems 向下对齐；core-feeding shrink 循环可继续缩小（行454-463） |
| `brcMode` | broadcast_copy_mode | internal_variable | tiling.cpp:467-486 | enum | w_min/w_max 拷入模式：0=NONE(DataCopyPad) / 1=NDDMA / 2=UB Broadcast（wts_arq_tiling_data.h:28-30） |
| `schMode` | nddma_schedule_mode | internal_variable | tiling.cpp:488-491 | enum | NDDMA 调度模式，仅 brcMode==NDDMA 时有意义：1=WITHOUT_LOOP（<=5 轴）/ 2=WITH_LOOP（>5 轴）（wts_arq_tiling_data.h:33-34） |
