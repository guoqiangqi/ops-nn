# stride_add 审查报告（第2轮）

**审查结果**: ❌ FAIL（共 6 个问题需修复）

## 问题清单

| #   | 维度       | 严重级别 | 问题描述                                                          | 涉及文件                           | 参考章节                                              |
| --- | ---------- | -------- | ----------------------------------------------------------------- | ----------------------------------- | ----------------------------------------------------- |
| 1   | 设计一致性 | MEDIUM   | MDE §5.2 kernel签名仍使用int64_t+THREAD_NUM=1024，未更新为INDEX_SIZE_T模板化+UintDiv，与§7.2不一致（文档内部矛盾） | 02_stride_add_mde.md §5.2 L323-L339 | MDE文档§7.2"Kernel类设计"L593-L610                   |
| 2   | 设计一致性 | MEDIUM   | MDE §5.2 kernel伪代码仍使用int64_t和常规除法，未更新为INDEX_SIZE_T+UintDiv，与代码实现不一致（文档内部矛盾） | 02_stride_add_mde.md §5.2 L394-L433 | MDE文档§1.3"竞品精度关键点"L57-L58; 代码stride_add_simt.h L62-L68 |
| 3   | 设计一致性 | MEDIUM   | MDE §5.2 Process伪代码不包含UintDiv参数(hwC0Magic等4参数)和INDEX_SIZE_T模板，与§7.2 VF签名不一致（文档内部矛盾） | 02_stride_add_mde.md §5.2 L449-L461 | MDE文档§7.2"Kernel类设计"L593-L610; 代码stride_add_simt.h L100-L130 |
| 4   | 设计一致性 | MEDIUM   | MDE §2.2线程切分表声明THREAD_NUM=1024 constexpr uint32_t，与§1.2/§7.2的INDEX_SIZE_T模板化线程数不一致（文档内部矛盾） | 02_stride_add_mde.md §2.2 L119     | MDE文档§1.2"关键设计决策"L43; §7.2 L590-L591         |
| 5   | 设计一致性 | HIGH     | apt.cpp uint32_t路径dispatch仅检查totalElements≤UINT32_MAX，x1NStride/x2NStride可能溢出uint32_t导致地址截断和计算错误 | stride_add_apt.cpp L35              | MDE文档§7.2"Kernel类设计"; op_dev_skill §4.3.2       |
| 6   | 设计一致性 | LOW      | apt.cpp定义StrideAddTilingKey enum{TILING_KEY_SCH_MODE_0}为死代码，命名与MDE §5.2伪代码的STRIDE_ADD_TPL_SCH_MODE_0不一致 | stride_add_apt.cpp L18-L21          | MDE文档§5.2 apt.cpp入口伪代码L475                    |

## 问题详细说明

### 问题5（HIGH）详细分析

apt.cpp line 35 的 dispatch 条件：
```cpp
if (tilingData.totalElements <= static_cast<int64_t>(UINT32_MAX)) {
    NsStrideAdd::Process<T, uint32_t>(...);
} else {
    NsStrideAdd::Process<T, uint64_t>(...);
}
```

此条件仅检查输出总元素数（totalElements）是否在 uint32_t 范围内。但 `x1NStride = C1_x1 × hwC0Size` 和 `x2NStride = C1_x2 × hwC0Size` 的值取决于输入的 C1 维度大小（C1_x1/C1_x2），可能远大于 c1_len。当 C1_x1/C1_x2 远大于 c1_len 时，x1NStride/x2NStride 可超过 UINT32_MAX，而 totalElements = N × c1_len × H × W × C0 仍在 uint32_t 范围内。

此时 `static_cast<uint32_t>(tilingData->x1NStride)` 会截断高位，导致 kernel 内地址计算 `nCoord * x1NStride + (x1C1Offset + cCoord) * hwC0Size + innerIdx` 使用错误的 stride 值，产生错误结果。

**触发条件**：输出 tensor 小（totalElements ≤ 4B）但输入 x1/x2 的 C1 维度大（C1_x1/C1_x2 × H × W × C0 > 4B）。

### 问题1-4（MEDIUM）详细说明

R1 修复声明"MDE已更新VF签名（INDEX_SIZE_T模板化 + UintDiv参数）"，但实际仅部分更新：
- ✅ §1.2 关键设计决策（L43）已更新
- ✅ §1.3 竞品精度关键点（L57-L58）已更新
- ✅ §5.2 参数计数（L342-L361）已更新（含UintDiv参数和INDEX_SIZE_T word计数）
- ✅ §4.4 DCache配置（L314）已更新为128KB
- ✅ §7.2 Kernel类设计（L593-L610）已更新
- ❌ §5.2 kernel函数签名（L323-L339）未更新
- ❌ §5.2 kernel伪代码（L394-L433）未更新
- ❌ §5.2 Process伪代码（L449-L461）未更新
- ❌ §2.2 线程切分策略表（L119）未更新

这些未更新章节与已更新章节（§1.2、§7.2、代码实现）存在内部矛盾，需要同步更新。

## PASS 项

| 维度       | 结果 |
| ---------- | ---- |
| 原型一致性 | PASS |
| 规范合规性 | PASS |

### 原型一致性 PASS 详情

| 检查项             | SE文档定义             | 代码实现               | 结果 |
| ------------------ | ---------------------- | ---------------------- | ---- |
| Input名称/顺序     | x1, x2                 | Input("x1"), Input("x2") | PASS |
| Output名称/顺序    | y                      | Output("y")            | PASS |
| Attr定义           | 3个REQUIRED_ATTR(Int)  | 3个AttrType(REQUIRED).Int() | PASS |
| kernel入口参数顺序 | x1,x2,y,workspace,tiling | GM_ADDR x1,x2,y,workspace,tiling | PASS |
| 入口函数名         | stride_add_apt         | stride_add (opFile.value=stride_add_apt) | PASS |
| infershape Shape   | [N,c1_len,H,W,C0]     | SetDim(1)=c1_len       | PASS |
| infershape Dtype   | y.dtype=x1.dtype       | def.cpp DataType映射自动推导 | PASS |
| aclnn接口          | x1→x2→attrs→y→ws→exec  | 不在SIMT代码范围，REG_OP匹配 | PASS |

### 规范合规性 PASS 详情

| 检查项                 | 代码实现                                         | 结果 |
| ---------------------- | ------------------------------------------------ | ---- |
| ATTR通过tilingData传递 | x1C1Offset/x2C1Offset/c1Len通过tilingData传VF    | PASS |
| inplace算子处理        | 非inplace算子，无Output重名                       | PASS |
| workspace使用          | workspace=GetLibApiWorkSpaceSize()，无多核交换    | PASS |
| Cache一致性            | 无Scalar写GM场景，DCache=128KB                    | PASS |
| tilingdata不可修改     | const指针传入Process，VF参数static_cast转换       | PASS |
| VF参数约束             | 所有VF参数为基本类型，无数组/结构体指针            | PASS |
| 线程数编译期常量       | sizeof(INDEX_SIZE_T)≤4?1024:512，与__launch_bounds__使用同一表达式 | PASS |
| tilingData无线程数字段 | tilingData不含threadNum/blockDimX                 | PASS |

审查时间: 2026-06-09