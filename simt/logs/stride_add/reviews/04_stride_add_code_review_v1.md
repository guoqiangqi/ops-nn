# stride_add 审查报告（第1轮）

**审查结果**: ❌ FAIL（共 4 个问题需修复）

## 问题清单

| #   | 维度       | 严重级别 | 问题描述                                                   | 涉及文件                                         | 参考章节                                         |
| --- | ---------- | -------- | ---------------------------------------------------------- | ------------------------------------------------ | ------------------------------------------------ |
| 1   | 设计一致性 | MEDIUM   | Kernel VF签名与MDE§5.1不一致：代码增加4个UintDiv参数并使用INDEX_SIZE_T模板替代int64_t，MDE原文使用固定int64_t且标注"暂不使用UintDiv"；代码符合审查要点8/9，但MDE文档未同步更新（文档内部矛盾） | op_kernel/arch35/stride_add_simt.h, op_kernel/stride_add_apt.cpp | MDE文档§5.1"SIMT Kernel函数签名"、§8.2"UintDiv快除优化" |
| 2   | 设计一致性 | MEDIUM   | VF参数计数与MDE§5.1不一致：MDE原文计为20 words，代码uint64路径实际为28 words（达到28×32bit上限），uint32路径为18 words；MDE参数计数需随UintDiv+INDEX_SIZE_T变更更新（文档内部矛盾） | op_kernel/arch35/stride_add_simt.h               | MDE文档§5.1"参数计数"                             |
| 3   | 设计一致性 | LOW      | DCACHE_SIZE与MDE§4.4不一致：代码硬编码128KB，MDE计算示例使用32KB  | op_host/arch35/stride_add_tiling.cpp             | MDE文档§4.4"DCache设置"                           |
| 4   | 设计一致性 | LOW      | SetLocalMemorySize调用与MDE§4.4描述不一致：MDE称"不使用SetLocalMemory"，代码实际调用了SetLocalMemorySize | op_host/arch35/stride_add_tiling.cpp             | MDE文档§4.4"UB缓冲规划"                           |

## PASS 项

| 维度       | 结果 |
| ---------- | ---- |
| 原型一致性 | PASS |
| 规范合规性 | PASS |

## 详细 PASS 项说明

### 原型一致性（维度1）全部 PASS

| 检查项             | SE文档标准                           | 代码实现                             | 结果 |
| ------------------ | ------------------------------------ | ------------------------------------ | ---- |
| Input名称/顺序     | x1, x2                               | Input("x1"), Input("x2")            | PASS |
| Output名称/顺序    | y                                    | Output("y")                          | PASS |
| Attr定义           | REQUIRED_ATTR x1_c1_offset/x2_c1_offset/c1_len (Int) | AttrType(REQUIRED).Int() 各项 | PASS |
| kernel入口参数顺序 | ATTR通过tilingData传递，不在入口参数 | x1C1Offset/x2C1Offset/c1Len从tilingData读取 | PASS |
| 入口函数名         | StrideAdd (PascalCase)               | stride_add (apt.cpp)                 | PASS |
| infershape Shape   | y=[N,c1_len,H,W,C0], dim[1]=c1_len   | SetDim(1, c1_len)                    | PASS |
| infershape Dtype   | y.dtype=x1.dtype                     | def.cpp DataType映射自动推导         | PASS |

### 规范合规性（维度3）全部 PASS

| 检查项               | 规范要求                         | 代码实现                         | 结果 |
| -------------------- | -------------------------------- | -------------------------------- | ---- |
| ATTR通过tilingData传递 | ATTR不在kernel入口参数           | tilingData->x1C1Offset等         | PASS |
| inplace算子处理      | 非inplace（输出shape与输入不同） | 无inplace处理                    | PASS |
| workspace使用        | 仅GetLibApiWorkSpaceSize         | currentWorkspace[0]=GetLibApiWorkSpaceSize | PASS |
| tilingdata不可修改   | kernel内只读tilingData           | 代码只读取tilingData字段         | PASS |
| VF参数约束           | 禁止传数组/结构体指针            | 无数组/结构体指针                | PASS |
| VF参数字数限制       | ≤28×32bit                        | uint32路径18 words, uint64路径28 words | PASS |

### 设计一致性（维度2）部分 PASS

| 检查项           | MDE文档标准           | 代码实现             | 结果 |
| ---------------- | --------------------- | -------------------- | ---- |
| Tiling策略       | 按total elements切分  | CeilDiv实现          | PASS |
| 空tensor处理     | needCoreNum=1/perCoreElements=0 | 初始化+if(totalElements>0)分支 | PASS |
| 并行方案         | Grid-Stride循环       | VF内Grid-Stride实现  | PASS |
| 数据类型支持     | fp16/fp32/bf16        | DTYPE_X1+if constexpr | PASS |
| BF16类型提升     | bf16→fp32→add→bf16    | __bfloat162float+__float2bfloat16 | PASS |
| TilingKey        | 单模式+DTYPE_宏       | STRIDE_ADD_TPL_SCH_MODE_0 | PASS |
| NC1HWC0物理shape | dim[1]=c1_len         | SetDim(1, c1_len)    | PASS |
| GetAttrPointer   | 指针判空+解引用       | GetAttrPointer+OP_CHECK_NULL+*ptr | PASS |
| 参数校验         | rank=5/C0=16/dtype一致 | OP_CHECK_IF全套校验  | PASS |
| Format配置       | DataType和Format均3项 | 3个dtype/3个format   | PASS |

## 问题补充说明

- 问题1和2属于"文档内部矛盾"类型：代码实现符合审查要点8（INDEX_SIZE_T模板化）和9（UintDiv快除），但MDE原文尚未同步更新。建议更新MDE文档§5.1和§8.2，将UintDiv和INDEX_SIZE_T纳入正式设计。
- 问题3和4为LOW级别非关键偏差：DCACHE_SIZE和SetLocalMemorySize的具体值/调用取决于平台配置，代码实现更贴合实际平台行为，建议MDE更新计算示例。

审查时间: 2026-06-09