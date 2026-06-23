# stride_add 审查报告（第3轮）

**审查结果**: ❌ FAIL（共 5 个问题需修复，均为 MDE 文档内部矛盾）

## 问题清单

| #   | 维度       | 严重级别 | 问题描述                                                                 | 涉及文件                         | 参考章节                                                     |
| --- | ---------- | -------- | ------------------------------------------------------------------------ | -------------------------------- | ------------------------------------------------------------ |
| 1   | 设计一致性 | MEDIUM   | MDE §5.1 kernel签名未更新INDEX_SIZE_T模板/UintDiv参数/双线程数，与§7.2和§1.2矛盾（文档内部矛盾） | 02_stride_add_mde.md §5.1上半部分 | MDE §7.2 "Kernel类设计"、§1.2 "关键设计决策"                |
| 2   | 设计一致性 | MEDIUM   | MDE §5.2 kernel伪代码未更新INDEX_SIZE_T/UintDiv，使用int64_t和硬件除法，与§7.2和§1.2矛盾（文档内部矛盾） | 02_stride_add_mde.md §5.2        | MDE §7.2 "Kernel类设计"、§1.3 "竞品精度关键点"              |
| 3   | 设计一致性 | MEDIUM   | MDE §5.3 apt.cpp/Process伪代码引用已删除的StrideAddTilingKey enum且缺少INDEX_SIZE_T dispatch，与实际代码和§7.2矛盾（文档内部矛盾） | 02_stride_add_mde.md §5.3        | MDE §7.2 "Kernel类设计"、op_kernel/stride_add_apt.cpp       |
| 4   | 设计一致性 | LOW      | MDE §2.2线程数表格只列THREAD_NUM=1024，未反映INDEX_SIZE_T双线程数(1024/512)，与§7.2矛盾（文档内部矛盾） | 02_stride_add_mde.md §2.2        | MDE §7.2 "Kernel类设计"                                      |
| 5   | 设计一致性 | LOW      | MDE §8.2称UintDiv"暂不使用作为后续优化选项"，与§1.3已实现的设计决策矛盾（文档内部矛盾） | 02_stride_add_mde.md §8.2        | MDE §1.2 "关键设计决策"、§1.3 "竞品精度关键点"              |

## PASS 项

| 维度       | 结果 | 说明 |
| ---------- | ---- | ---- |
| 原型一致性 | PASS | Input/Output/Attr名称顺序均与SE §5对齐；ATTR通过tilingData传递；Infershape y.shape[1]=c1_len与SE一致；入口函数名stride_add符合规范 |
| 规范合规性 | PASS | VF参数计数:uint32_t路径18 words/uint64_t路径28 words均合规；tilingData为const指针不可修改；workspace=GetLibApiWorkSpaceSize；DCache 128KB配置正确；无数组/结构体指针传VF；无inplace处理需求 |

## R2 已修复问题确认

| # | R2问题 | 修复状态 | 验证说明 |
| - | ------ | -------- | -------- |
| 1 | apt.cpp uint32_t路径dispatch条件扩展 | ✅ 已修复 | 代码检查6个INDEX_SIZE_T参数(totalElements+x1NStride+x2NStride+hwC0Size+c1Len+perCoreElements)是否在UINT32_MAX范围 |
| 2 | 死代码enum(StrideAddTilingKey)删除 | ✅ 已修复 | apt.cpp直接使用STRIDE_ADD_TPL_SCH_MODE_0宏常量，tiling_key.h无enum定义 |
| 3 | 编译通过/.run包生成 | ✅ 已确认 | R2修复记录确认 |
| 4 | MDE文档同步更新 | ⚠️ 部分更新 | §7.2/§1.2/§1.3/§5.1参数计数已更新，但§5.1签名/§5.2伪代码/§5.3伪代码/§2.2线程数/§8.2优化空间未同步，导致5处内部矛盾 |

## 详细校验记录

### 维度1：原型一致性 ✅ PASS

| 检查项 | SE定义 | 代码实现 | 结果 |
| ------ | ------ | -------- | ---- |
| Input名称/顺序 | x1, x2 | Input("x1"), Input("x2") | ✅ |
| Output名称/顺序 | y | Output("y") | ✅ |
| Attr定义 | REQUIRED_ATTR x1_c1_offset/Int, REQUIRED_ATTR x2_c1_offset/Int, REQUIRED_ATTR c1_len/Int | Attr("x1_c1_offset").AttrType(REQUIRED).Int(), Attr("x2_c1_offset").AttrType(REQUIRED).Int(), Attr("c1_len").AttrType(REQUIRED).Int() | ✅ |
| Dtype集合 | DT_FLOAT, DT_FLOAT16, DT_BF16 | {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16} | ✅ |
| Format | NC1HWC0 | {ge::FORMAT_NC1HWC0, ...} | ✅ |
| kernel入口参数顺序 | x1, x2, y (inputs→output) | GM_ADDR x1, GM_ADDR x2, GM_ADDR y | ✅ |
| ATTR不在kernel入口 | ATTR通过tilingData传递 | x1C1Offset/x2C1Offset从tilingData获取 | ✅ |
| Infershape Shape推导 | y.shape[1]=c1_len(C1块数) | yShape->SetDim(1, c1_len) | ✅ |
| Infershape Dtype推导 | y.dtype=x1.dtype | def.cpp DataType映射自动推导 | ✅ |
| 入口函数名 | StrideAdd(REG_OP PascalCase) | stride_add(apt.cpp snake_case) | ✅ |
| 动态输入/输出 | 无 | 无 | ✅ |

### 维度2：设计一致性 ❌ FAIL（5个MDE文档内部矛盾）

**代码实现与MDE §7.2/§1.2一致的部分**：

| 检查项 | MDE设计(§7.2/§1.2) | 代码实现 | 结果 |
| ------ | ------------------ | -------- | ---- |
| INDEX_SIZE_T模板化 | template<typename T, typename INDEX_SIZE_T> | stride_add_simt.h: template<typename T, typename INDEX_SIZE_T> | ✅ |
| 双线程数 | 32bit:1024, 64bit:512 | __launch_bounds__(sizeof(INDEX_SIZE_T)<=4?1024:512) | ✅ |
| UintDiv快除 | idx/hwC0Size和outerIdx/c1Len用UintDiv | hwC0Magic/hwC0Shift, c1LenMagic/c1LenShift | ✅ |
| INDEX_SIZE_T dispatch | apt.cpp根据参数位宽选择uint32_t/uint64_t | use32Bit条件分支 | ✅ |
| Tiling策略 | 按total elements切分, minPerCore=1024 | MIN_PER_CORE_ELEMENTS=1024, CeilDiv | ✅ |
| TilingKey | 单模式+DTYPE_宏 | STRIDE_ADD_TPL_SCH_MODE_0, DTYPE_X1 | ✅ |
| bf16类型提升 | bf16→fp32→add→bf16 | if constexpr + __bfloat162float/__float2bfloat16 | ✅ |
| 空 tensor | totalElements=0→needCoreNum=1/perCoreElements=0 | 代码if(totalElements>0)分支 | ✅ |
| DCache | 128KB | DCACHE_SIZE=128*1024 | ✅ |

**MDE文档内部矛盾**（代码正确但MDE内部不一致）：

| 位置 | 矛盾描述 | 与之矛盾的MDE章节 |
| ---- -------- | ---------------- |
| §5.1签名(322-339行) | 使用int64_t+固定THREAD_NUM=1024，无INDEX_SIZE_T/UintDiv | §7.2(INDEX_SIZE_T+UintDiv+双线程数)、§5.1参数计数(UintDiv已列入) |
| §5.2伪代码(393-434行) | 使用int64_t索引+硬件除法，无UintDiv | §7.2、§1.3(UintDiv快除已实现) |
| §5.3伪代码(467-480行) | 引用StrideAddTilingKey enum+无INDEX_SIZE_T dispatch | §7.2、实际代码(enum已删除+use32Bit分支) |
| §2.2(119行) | THREAD_NUM=1024(单值) | §7.2(THREAD_NUM_32BIT=1024+THREAD_NUM_64BIT=512) |
| §8.2(727行) | UintDiv"暂不使用" | §1.2(已选择UintDiv)、§1.3(已实现) |

### 维度3：规范合规性 ✅ PASS

| 检查项 | 规范要求 | 代码实现 | 结果 |
| ------ | -------- | -------- | ---- |
| ATTR通过tilingData传递 | ATTR不在kernel入口参数 | x1C1Offset/x2C1Offset从tilingData获取 | ✅ |
| inplace算子处理 | Input/Output重名时Output加_out | 非inplace算子(SE §5.6确认) | ✅ |
| workspace使用 | 多核数据交换需workspace | 无用户workspace，仅GetLibApiWorkSpaceSize | ✅ |
| DCache配置 | SetLocalMemorySize设置 | ubSize-DCACHE_SIZE-STATIC_UB_ESTIMATE | ✅ |
| tilingdata不可修改 | tilingData为const指针 | Process接收const StrideAddTilingData* | ✅ |
| VF参数约束 | 禁止传数组/结构体指针 | 所有VF参数为scalar(INDEX_SIZE_T/int32_t/__gm__ T*) | ✅ |
| VF参数计数 | ≤28个32bit words | uint32_t:18 words, uint64_t:28 words | ✅ |
| Cache一致性 | Scalar写GM后需DataCacheCleanAndInvalid | 无Scalar→GM写入场景 | ✅ |

审查时间: 2026-06-09 22:30:00