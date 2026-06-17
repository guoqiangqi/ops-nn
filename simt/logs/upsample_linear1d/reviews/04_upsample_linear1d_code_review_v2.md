# upsample_linear1d 审查报告（第2轮）

**审查结果**: ✅ PASS

| 维度       | 结果 |
| ---------- | ---- |
| 原型一致性 | PASS |
| 设计一致性 | PASS |
| 规范合规性 | PASS |

## R1 问题修复确认

| # | R1问题描述 | 修复状态 | 验证结果 |
|---|-----------|---------|---------|
| 1 | tiling.cpp 中 SetLocalMemorySize 调用偏离 MDE 设计 | 已修复（删除调用） | ✅ tiling.cpp 无 SetLocalMemorySize 调用，与 MDE 4.4节"不调用 SetLocalMemory，UB 全部留给 DCache"一致 |

## 详细校验记录

### 维度1：原型一致性

| 检查项 | SE文档定义 | 代码实现 | 结果 |
|--------|-----------|----------|------|
| Input 名称 | x | `Input("x")` | PASS |
| Input dtype集合 | {DT_FLOAT16, DT_FLOAT, DT_BF16} | {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}（集合一致，配对正确） | PASS |
| Output 名称 | y | `Output("y")` | PASS |
| Output dtype集合 | {DT_FLOAT16, DT_FLOAT, DT_BF16} | {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16} | PASS |
| REQUIRED_ATTR output_size | ListInt | `.AttrType(REQUIRED).ListInt()` | PASS |
| ATTR align_corners | Bool, 默认false | `.AttrType(OPTIONAL).Bool(false)` | PASS |
| ATTR scale | Float, 默认0.0 | `.AttrType(OPTIONAL).Float(0.0)` | PASS |
| kernel入口参数顺序 | x→y→workspace→tiling | 完全一致 | PASS |
| 入口函数名 | UpsampleLinear1d | upsample_linear1d（snake_case kernel名） | PASS |
| Shape推导 | y=[N,C,outputSize[0]] | yShape=[xDim0, xDim1, outLen] | PASS |
| Dtype推导 | y.dtype=x.dtype | Input/Output DataType配对一致 | PASS |
| 动态输入/输出 | 无 | 无 | PASS |

### 维度2：设计一致性

| 检查项 | MDE文档 | 代码实现 | 结果 |
|--------|---------|----------|------|
| Tiling策略 | totalNum=N*C*outputLength, minPerCore=1024 | 代码逻辑完全匹配 | PASS |
| 并行方案 | Grid-Stride, COPY=1024线程, INTERP=512线程 | constexpr常量定义 | PASS |
| 数据类型支持 | float32/float16/bfloat16 3组 | DataType 3组配对 | PASS |
| TilingKey枚举 | schMode: 0=COPY, 1=INTERP | 宏定义完全匹配 | PASS |
| TilingData结构 | 6字段 | 结构体6字段完全匹配 | PASS |
| rwidth计算 | Host侧double→float | ComputeRwidthAndOffset完全匹配 | PASS |
| srcOffset计算 | alignCorners分支消除 | 代码逻辑完全匹配 | PASS |
| CopySimt算法 | 直接复制 | output_gm[idx]=input_gm[idx] | PASS |
| InterpSimt算法 | 6步插值流程 | 代码6步完全匹配 | PASS |
| Process函数 | ProcessCopy/ProcessInterp | 代码完全匹配 | PASS |
| UintDiv预计算 | __aicore__作用域 | GetUintDivMagicAndShift在ProcessInterp中 | PASS |
| DCache/UB | 不调用SetLocalMemorySize | 无调用（R1已修复） | PASS |
| scales>0重算 | infershape+tiling均含 | 两处均实现 | PASS |

### 维度3：规范合规性

| 检查项 | 规范要求 | 代码实现 | 结果 |
|--------|----------|----------|------|
| ATTR传递方式 | 通过tilingData | kernel入口不含ATTR参数 | PASS |
| inplace处理 | 无inplace版本 | Input/Output名称不同 | PASS |
| workspace | 仅系统workspace | GetWorkspaceSize仅设系统workspace | PASS |
| Cache一致性 | 无Scalar写GM场景 | 无此场景 | PASS |
| tilingData不可修改 | const指针 | `const UpsampleLinear1dTilingData*` | PASS |
| VF参数约束 | 标量/GM指针 | 所有VF参数为标量+GM指针 | PASS |
| 线程数为编译期常量 | constexpr | constexpr THREAD_NUM_COPY/INTERP | PASS |

审查时间: 2026-06-08