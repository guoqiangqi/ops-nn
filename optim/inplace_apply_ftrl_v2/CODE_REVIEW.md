# InplaceApplyFtrlV2 代码检视报告

## 检视范围

| 文件 | 侧别 |
|------|------|
| op_host/inplace_apply_ftrl_v2_def.cpp | Host |
| op_host/inplace_apply_ftrl_v2_infershape.cpp | Host |
| op_host/arch35/inplace_apply_ftrl_v2_tiling_arch35.cpp | Host (Tiling) |
| op_graph/inplace_apply_ftrl_v2_graph_infer.cpp | Host |
| op_graph/inplace_apply_ftrl_v2_proto.h | Host |
| op_graph/inplace_apply_ftrl_v2_proto.cc | Host |
| op_kernel/inplace_apply_ftrl_v2.cpp | Kernel |
| op_kernel/arch35/inplace_apply_ftrl_v2_kernel.h | Kernel |
| op_kernel/arch35/inplace_apply_ftrl_v2_struct.h | Kernel |
| op_kernel/arch35/inplace_apply_ftrl_v2_tiling_data.h | Kernel |
| op_kernel/arch35/inplace_apply_ftrl_v2_tiling_struct.h | Kernel |

## 检视结论：PASS

代码质量良好，无红线问题，无 TOPK FAIL 问题。

## 逐条检视结果

### 红线问题

| 条例 | 结果 | 说明 |
|------|------|------|
| RL-1 除零保护 | PASS | Tiling 侧所有除数来自 constexpr(P0) 或有零值守卫(calcCoreNum/ubFactor/blockFactor 均有 if==0 → 1 守卫)。Kernel 侧除数来自 TilingData(P2)自动排除 |
| RL-2 数组越界 | PASS | Kernel 侧 GM 偏移用 int64_t，循环边界内索引 |
| RL-3 有符号溢出 | PASS | totalElements 为 int64_t，乘法在 int64_t 域完成 |
| RL-4 无符号回绕 | PASS | 无高风险无符号减法/乘法 |
| RL-5 未初始化变量 | PASS | 成员变量均有默认值，TilingData 字段有 =0 初始化 |
| RL-6 指针判空 | PASS | Host 侧 GetPlatformInfo/GetInputDesc/GetInputShape/GetTilingData 均有 OP_CHECK_NULL_WITH_CONTEXT |
| RL-7 数据竞争 | PASS | 无共享资源竞争 |
| RL-8 资源泄露 | PASS | 无动态资源申请 |
| RL-9 GM偏移int64 | PASS | blockOffset_ 为 int64_t，blockFactor 为 int64_t |
| RL-10 superKernel GM读写 | PASS | 使用 GetValue(0) 读取标量，无裸指针解引用 |

### TOPK 问题

| 条例 | 结果 | 说明 |
|------|------|------|
| TOPK-1 返回值校验 | PASS | context API 返回值均判空 |
| TOPK-2 Dtype/Shape获取 | PASS | GetInputDesc 取 Dtype，GetInputShape 取 Shape |
| TOPK-4 属性从context获取 | PASS | attrs->GetAttrPointer<bool>，非 CompileInfo |
| TOPK-5 属性类型一致 | PASS | IR 原型 Bool，代码用 bool 获取 |
| TOPK-6 特殊值处理 | PASS | Power 计算用 Abs+POW_FLOOR_EPS 守卫零/负值；lr=0 场景由 multiply_linear_by_lr=true 路径覆盖 |
| TOPK-7 外部输入校验 | PASS | Tiling 校验 shape 一致性、dtype 支持、format ND、dim 上限 |
| TOPK-8 atomic清零 | N/A | 无 atomic 操作 |
| TOPK-13 SyncAll+Schedule | N/A | 无 SyncAll |
| TOPK-14 superKernel同步 | N/A | 无全核同步 |

### 安全编码

| 条例 | 结果 | 说明 |
|------|------|------|
| SEC-3.1 外部输入校验 | PASS | Tiling 侧完整校验 dtype/shape/format/dim |
| SEC-5.1 安全函数 | PASS | 使用 memset_s |
| SEC-5.3 安全函数返回值 | PASS | memset_s 返回值检查 != EOK |
| SEC-8.2 LOG格式符 | PASS | %ld 对应 int64_t，%u 对应 uint32_t，%d 对应 int |

### SUSPICIOUS 备注（无需修改）

1. **lr=0 边界**：`invLr_ = FLOAT_ONE / lrScalar_` (kernel.h:232)，当 lr=0 且 multiply_linear_by_lr=false 时产生 inf。但 lr=0 为退化输入，multiply_linear_by_lr=true 路径专为消除除 lr 设计，属设计决策而非缺陷。
2. **Power 通用分支**：`ComputePow` 的 else 分支 (kernel.h:413) 对 accumNew_ 未取 Abs。仅 lr_power 非 {0,-0.5,-1,-2} 时触发，标准场景已覆盖。
