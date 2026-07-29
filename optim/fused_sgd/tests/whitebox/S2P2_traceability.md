# 参数推导可追溯性报告：fused_sgd (npu_arch=DAV_3510, soc_version=ASCEND950, chip_model=Ascend950PR, core_count=64, ub_size=248)

## Group: default

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `context_->SetTilingKey(0)` | fused_sgd_tiling.cpp:295 | tiling key 恒为 0，host 侧无 shape 分支；单一 group |
| `paramsDtype == DT_FLOAT / DT_BF16 / DT_FLOAT16` | fused_sgd_tiling.cpp:187-188 | dtype 必须三选一，否则 tiling 失败；dtype 不参与 key 公式，分派在 kernel 编译期 |
| `#if (ORIG_DTYPE_PARAMS == DT_BF16)` → `FusedSgdRegbase<bfloat16_t, float>` | arch35/fused_sgd.cpp:62 | 路径 T1K1，kernel 编译期 BF16 特化 |
| `#elif (ORIG_DTYPE_PARAMS == DT_FLOAT16)` → `FusedSgdRegbase<half, float>` | arch35/fused_sgd.cpp:67 | 路径 T1K2，kernel 编译期 FP16 特化 |
| `#elif (ORIG_DTYPE_PARAMS == DT_FLOAT32)` → `FusedSgdRegbase<float, float>` | arch35/fused_sgd.cpp:72 | 路径 T1K3，kernel 编译期 FP32 特化 |

### 内部变量 → params 等价推导

本 group 无 internal_variables 条件回溯。三条路径的唯一 path 级条件均为编译期 dtype 宏 `ORIG_DTYPE_PARAMS`（input_variable，直接映射 params_dtype），不经内部变量计算链。

`usedCoreNum_`/`tensorsPerCore_`/`coreCalcMax_` 均为纯 tiling 输出量（由 tensorNum、shape、dtypeSize、ubSize 计算），不出现在任何 path condition 中，不构成路由维度，故无需回溯，也不写入 constraint_note 的数值约束。

### constraint_note 校验

constraint_note 中出现的所有数值与条件均可溯源，无中间变量残留：

| constraint_note 片段 | 溯源 |
|---------------------|------|
| tiling key 恒为 0 | fused_sgd_tiling.cpp:295（上表触发条件） |
| tensorNum 1..50 | 接口约束（aclnn CheckTensorListCount + Ascend C DYNAMIC TensorList 上限，S2P1_operator_model.json inputs.params.tensor_count） |
| usedCoreNum=min(tensorNum,64)、tensorsPerCore | fused_sgd_tiling.cpp:251-252（纯 tiling 输出，非路由约束，仅作背景说明） |
| params/grads/momentum_buffer_list 同 shape 同 dtype | fused_sgd_tiling.cpp:222-243（shape 校验）、164-193（dtype 校验） |
| dtype∈{float32,float16,bfloat16} | fused_sgd_tiling.cpp:187-188 |
| 属性/可选输入标志不产生分支 | fused_sgd_tiling.cpp:100-152,286-287 |
| tensorNum(50) * shape(200) 之积 ≤ 10000 | Step 3.1 乘积约束（group_dims hi 乘积上限） |

### 复合维度映射

本 group 无耦合维度，所有路由维度独立取值。dtype 为唯一路由维度，由 per_dtype 分桶承载（bfloat16→T1K1、float16→T1K2、float32→T1K3），tensorNum 与 shape 为非路由 group 级维度，独立随机采样。
