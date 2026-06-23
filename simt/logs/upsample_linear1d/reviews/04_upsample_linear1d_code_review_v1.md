# upsample_linear1d 审查报告（第1轮）

**审查结果**: ❌ FAIL（共 1 个问题需修复）

## 问题清单

| # | 维度 | 严重级别 | 问题描述 | 涉及文件 | 参考章节 |
|---|------|----------|----------|----------|----------|
| 1 | 设计一致性 | MEDIUM | tiling.cpp 调用了 SetLocalMemorySize(ubSize-128KB)，将UB划分为128KB local memory + 128KB DCache；MDE文档明确要求不调用SetLocalMemorySize、UB全部留给DCache（约248KB） | op_host/arch35/upsample_linear1d_tiling.cpp | MDE文档第4.4节"DCache设置"及第4.3节"UB缓冲规划" |

## PASS 项

| 维度 | 结果 |
|------|------|
| 原型一致性 | PASS |
| 规范合规性 | PASS |
| 设计一致性（除SetLocalMemorySize外） | PASS |

### 原型一致性详细检查结果

| 检查项 | 结果 |
|--------|------|
| Input名称(x)/顺序 | PASS |
| Output名称(y)/顺序 | PASS |
| REQUIRED_ATTR output_size (ListInt) | PASS |
| ATTR align_corners (Bool, 默认false) | PASS |
| ATTR scale (Float, 默认0.0) | PASS |
| DataType组合 (fp32/fp16/bf16) | PASS |
| Kernel入口参数顺序 (x,y,workspace,tiling) | PASS |
| 入口函数名 (upsample_linear1d) | PASS |
| infershape Shape推导 (y=[N,C,outputSize]) | PASS |
| infershape Dtype推导 (y.dtype=x.dtype) | PASS |
| aclnn接口参数顺序对齐 | PASS |

### 规范合规性详细检查结果

| 检查项 | 结果 |
|--------|------|
| ATTR通过tilingData传递，不在入口参数 | PASS |
| 非inplace算子(Input/Output不同名) | PASS |
| 无多核数据交换需求，workspace仅系统预留 | PASS |
| 无Scalar写GM，无需Cache flush | PASS |
| tilingData以const指针传递，不可修改 | PASS |
| VF参数均为标量/GM指针，无数组/结构体指针 | PASS |

审查时间: 2026-06-08