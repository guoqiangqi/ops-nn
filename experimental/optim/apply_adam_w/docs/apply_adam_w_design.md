# **需求背景**

## **需求来源**

基于 TBE ApplyAdamW 算子历史版本（`apply_adam_w.py`），使用 Ascend C 编程语言进行改造，以提升算子在昇腾芯片上的执行效率和泛化能力。

## **TBE源码分析**

通过对 TBE 内置 ApplyAdamW 算子源码（`apply_adam_w.py` 中 `_gt_compute`、`_output_m_compute`、`_output_v_compute`、`_var_t_compute`、`apply_adam_w_compute` 及顶层 `apply_adam_w()` 函数）进行逐行分析，当前支持的能力与核心逻辑如下。
路径：/usr/local/Ascend/ascend-toolkit/latest/opp/builtin/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/apply_adam_w.py 
没有记录算子原型和算子信息库

### **1. 支持的数据类型**

TBE 内置 ApplyAdamW 支持 3 种数据类型：

| 数据类型 | 字节大小 | 说明 |
| -------- | -------- | ---- |
| float16  | 2        |      |
| float32  | 4        |      |
| bfloat16 | 2        |      |

### **2. 精度保护机制（cast 行为）**

TBE 实现对三种 dtype 的 cast 策略：

- **float16**：TVM/TBE 框架在调度层面自动处理类型转换。`apply_adam_w()` 外层通过 `compute_type = var.get("dtype").lower()` 统一指定计算 dtype，所有 TVM placeholder 均使用同一 dtype。TBE DSL 的 `vmul`、`vadd` 等指令在编译期由 auto_schedule 自动选择合适精度，算子注册时 `support_bfp16=True` 标志启用 bfloat16 支持。
- **bfloat16**：与 float16 类似，通过 `support_bfp16=True` 标志由框架自动处理精度。TBE 代码中不区分 float16/bfloat16 的 cast 分支，两者走同一条计算路径。
- **float32**：全程无 cast，直接计算。

### **3. 数学公式**

TBE ApplyAdamW 的核心计算流程如下：

```
if maximize:
    gt = -grad
else:
    gt = grad

m_out = m * beta1 - (beta1 + (-1)) * gt
      = m * beta1 + (1 - beta1) * gt

v_out = v * beta2 - (beta2 + (-1)) * gt * gt
      = v * beta2 + (1 - beta2) * gt^2

var_t = var * (1 + (-lr * weight_decay))
      = var * (1 - lr * wd)

beta1_power_out = beta1_power * beta1
beta2_power_out = beta2_power * beta2

beta2_power_out_sub_1 = beta2_power_out - 1
beta1_power_out_sub_1 = beta1_power_out - 1

if amsgrad:
    max_grad_norm_out = max(max_grad_norm, v_out)
    v_t_left = vmuls(max_grad_norm_out, s_neg_one)
else:
    v_t_left = vmuls(v_out, s_neg_one)

v_t = vdiv(v_t_left, beta2_power_out_sub_1)
denom = vadd(vsqrt(v_t), epsilon)

step_size = vdiv(lr, beta1_power_out_sub_1)

var_out = vadd(var_t, vmul(step_size, vdiv(m_out, denom)))
```

### **TBE 整体流程图**

详见 [flowcharts/14_tbe_overall.mmd](flowcharts/14_tbe_overall.mmd)

### **TBE 流程图索引**

| 编号 | 文件名 | 内容说明 |
|------|--------|----------|
| 08 | [08_tbe_gt_compute.mmd](flowcharts/08_tbe_gt_compute.mmd) | `_gt_compute`（梯度取反/保持） |
| 09 | [09_tbe_output_m_compute.mmd](flowcharts/09_tbe_output_m_compute.mmd) | `_output_m_compute`（一阶动量更新：m*beta1 + (1-beta1)*gt） |
| 10 | [10_tbe_output_v_compute.mmd](flowcharts/10_tbe_output_v_compute.mmd) | `_output_v_compute`（二阶动量更新：v*beta2 + (1-beta2)*gt^2） |
| 11 | [11_tbe_var_t_compute.mmd](flowcharts/11_tbe_var_t_compute.mmd) | `_var_t_compute`（weight decay：var*(1-lr*wd)） |
| 12 | [12_tbe_apply_adam_w_compute.mmd](flowcharts/12_tbe_apply_adam_w_compute.mmd) | `apply_adam_w_compute`（主计算函数 26 步） |
| 13 | [13_tbe_apply_adam_w.mmd](flowcharts/13_tbe_apply_adam_w.mmd) | `apply_adam_w`（外层调度：placeholder → classify → auto_schedule → build） |
| 14 | [14_tbe_overall.mmd](flowcharts/14_tbe_overall.mmd) | 整体流程（从输入到输出的 16 步执行顺序） |

# **需求分析**

## **外部组件依赖**

不涉及外部组件依赖。

## **内部适配模块**

适配 Aclnn 接口调用。

## **需求模块设计**

### **算子原型**

| **名称** | **类别** | **dtype** | **format** | **shape** | **介绍** |
| -------- | -------- | --------- | ---------- | --------- | -------- |
| var | 输入 | float16 / float32 / bfloat16 | ND | all | 待优化参数 |
| m | 输入 | float16 / float32 / bfloat16 | ND | 与 var 相同 | 一阶动量 |
| v | 输入 | float16 / float32 / bfloat16 | ND | 与 var 相同 | 二阶动量 |
| beta1_power | 输入 | float16 / float32 / bfloat16 | ND | [1] | beta1 的幂次累积 |
| beta2_power | 输入 | float16 / float32 / bfloat16 | ND | [1] | beta2 的幂次累积 |
| lr | 输入 | float16 / float32 / bfloat16 | ND | [1] | 学习率 |
| weight_decay | 输入 | float16 / float32 / bfloat16 | ND | [1] | 权重衰减系数 |
| beta1 | 输入 | float16 / float32 / bfloat16 | ND | [1] | 一阶矩估计衰减率 |
| beta2 | 输入 | float16 / float32 / bfloat16 | ND | [1] | 二阶矩估计衰减率 |
| epsilon | 输入 | float16 / float32 / bfloat16 | ND | [1] | 数值稳定性常量 |
| grad | 输入 | float16 / float32 / bfloat16 | ND | 与 var 相同 | 梯度 |
| max_grad_norm | 输入 | float16 / float32 / bfloat16 | ND | 与 var 相同 | amsgrad 最大梯度范数 |
| var | 输出 | float16 / float32 / bfloat16 | ND | 与 var 相同 | 优化后的参数 |
| m | 输出 | float16 / float32 / bfloat16 | ND | 与 var 相同 | 更新后的一阶动量 |
| v | 输出 | float16 / float32 / bfloat16 | ND | 与 var 相同 | 更新后的二阶动量 |

**属性**：

| **名称** | **类型** | **说明** |
| -------- | -------- | -------- |
| amsgrad | bool | 是否使用 AMSGrad 变体，默认 false |
| maximize | bool | 是否最大化目标函数（取负梯度），默认 false |

## **算子支持型号**

Atlas A2 训练系列产品 / Atlas 800I A2 推理产品
# **需求详细设计**

## **使能方式**

| **上层框架** | **涉及的框架勾选** |
| ------------ | ------------------ |
| TF训练/推理 | |
| Pytorch训练/推理 | |
| ATC推理 | |
| Aclnn直调 | √ |
| OPAT调优 | |
| SGAT子图切分 | |

## **需求总体设计**

### **host侧设计方案**

ApplyAdamW 算子在 host 侧负责计算输出 shape、tiling 参数和分核策略。

#### **1) InferShape**

输出 shape 与输入 shape 完全一致：
- `output[0] (var)` = `input[0] (var)` shape
- `output[1] (m)` = `input[1] (m)` shape
- `output[2] (v)` = `input[2] (v)` shape

#### **2) 分核策略**

以总元素数 `totalElements` 为任务量，按可用 AI Core 数 `coreNum`（上限 32）均分。
- 每核基础元素数按 32B block 对齐分配。
- `tailBlockNum` 个核分配 `bigCoreDataNum` 个元素，其余核分配 `smallCoreDataNum` 个元素。
- 空 tensor（`totalElements <= 0`）时只启用 1 个核。

#### **3) UB 容量计算**

采用动态计算每个 Element 所需的精确字节数（`bytesPerElement`），综合考虑数据类型和 amsgrad 开关：

- **队列张量开销**：基础 7 个张量（var, m, v, grad, var_out, m_out, v_out）双缓冲；amsgrad 开启时额外加 1 个 max_grad_norm 队列。
- **临时缓存开销**：
  - FP16/BF16：需 6 个 float32 临时缓存（tmpBuf0~tmpBuf5），用于上抛到 float32 计算
  - FP32：需 2 个 float32 临时缓存（tmpBuf0~tmpBuf1）

以 32B block 为最小切分单位，计算 UB 可容纳的 block 数，进而得到 `tileDataNum`。

#### **4) TilingKey 映射**

| TilingKey | 说明 |
| --------- | ---- |
| ELEMENTWISE_TPL_SCH_MODE_0 | 通用调度模式 |

#### **5) 空输入处理**

`totalElements <= 0` 时，tiling data 全部置 0，`blockDim = 1`，直接返回。

### **kernel侧设计方案**

Kernel 侧执行 Init 和 Process 两个阶段。

1. **初始化阶段（Init）**：
   - 读取 TilingData 参数。
   - 根据 blockIdx 计算本核负责的 `coreDataNum`、`tileNum`、`tailDataNum` 和 `globalOffset`。
   - 初始化 `GlobalTensor` GM 地址（var, m, v, grad, var_out, m_out, v_out, max_grad_norm）。
   - 读取 scalar 输入（beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon）并预计算常量：
     - `beta1_sub_1 = beta1 - 1`
     - `beta2_sub_1 = beta2 - 1`
     - `decay_factor = 1 - lr * wd`
     - `step_size = lr / (beta1_power * beta1 - 1)`
     - `inv_b2p_sub_1 = 1 / (beta2_power * beta2 - 1)`
   - 分配 UB 缓冲：
     - VECIN 队列：var, m, v, grad（+ max_grad_norm 如果 amsgrad）
     - VECOUT 队列：var_out, m_out, v_out
     - VECCALC 临时缓冲：FP16/BF16 需 6 个 float32 buf；FP32 需 2 个 float buf

2. **处理阶段（Process）**：
   - 循环 `tileNum` 次处理每 tile 数据。
   - 每个 tile 执行 CopyIn -> Compute -> CopyOut 三阶段流水线。
   - 最后一 tile 使用 `tailDataNum`。

3. **计算阶段（Compute）——严格对齐 TBE legacy 执行顺序**：

   **FP16/BF16 路径**：
   - Cast 输入到 float32（CAST_NONE）
   - Step 1: `gt = grad * (-1 if maximize)`  [Muls]
   - Step 2: `m_out = m * beta1 + (1-beta1) * gt`  [Muls, Muls, Add]
   - Step 3: `v_out = v * beta2 + (1-beta2) * gt^2`  [Mul, Muls, Muls, Add]
   - Step 4: `var_t = var * (1 - lr * wd)`  [Muls]
   - Step 9: amsgrad branch  [Cast, Max, Muls / Muls]
   - Step 10-12: `denom = sqrt(-v/(b2p_out-1)) + eps`  [Muls, Sqrt, Adds]
   - Step 14-15: `m / denom * step_size`  [Div, Muls]
   - Step 16: `var_out = var_t + update`  [Add]
   - Cast 回写：BF16 -> CAST_RINT，FP16 -> CAST_ROUND

   **FP32 路径**：
   - 直接原位计算，无需 cast
   - 执行顺序与 FP16/BF16 路径完全一致
   - 输出直接通过 DataCopy

### **Ascend C Kernel 流程图**

#### **1. Kernel 入口流程图**

详见 [flowcharts/01_kernel_entry.mmd](flowcharts/01_kernel_entry.mmd)

#### **2. Init 流程图**

详见 [flowcharts/02_init.mmd](flowcharts/02_init.mmd)

#### **3. Process 流程图**

详见 [flowcharts/03_process.mmd](flowcharts/03_process.mmd)

#### **4. CopyIn 流程图**

详见 [flowcharts/04_copyin.mmd](flowcharts/04_copyin.mmd)

#### **5. Compute 流程图（FP16/BF16 路径）**

详见 [flowcharts/05_compute_fp16_bf16.mmd](flowcharts/05_compute_fp16_bf16.mmd)

#### **6. Compute 流程图（FP32 路径）**

详见 [flowcharts/06_compute_fp32.mmd](flowcharts/06_compute_fp32.mmd)

#### **7. CopyOut 流程图**

详见 [flowcharts/07_copyout.mmd](flowcharts/07_copyout.mmd)

## **Custom 与 TBE 算法一致性校验**

经逐指令对比，Custom kernel Compute() 与 TBE `apply_adam_w_compute()` 的执行顺序完全一致：

| 步骤 | TBE 指令 | Custom (FP16/BF16) | Custom (FP32) | 一致？ |
|------|----------|-------------------|---------------|--------|
| 1 | `vmuls(grad, ±1)` | `Muls(gF, -1.0f)` | `Muls(gradL, -1.0f)` | ✓ |
| 2 | `vmul+vadds+vmul+vsub` | `Muls+Muls+Add` | `Muls+Muls+Add` | ✓ |
| 3 | `vmul+vadds+vmul+vmul+vsub` | `Mul+Muls+Muls+Add` | `Mul+Muls+Muls+Add` | ✓ |
| 4 | `vmuls+vmul+vadds+vmul` | `Muls(decay_factor)` | `Muls(decay_factor)` | ✓ |
| 5-6 | `vmul(beta1_power, beta1)` `vmul(beta2_power, beta2)` | Init 预计算 scalar | Init 预计算 scalar | ✓ |
| 7-8 | `vadds(b2p_out, -1)` `vadds(b1p_out, -1)` | Init 预计算 scalar | Init 预计算 scalar | ✓ |
| 9 | `vmax+vmuls` (amsgrad) / `vmuls` | `Cast+Max+Muls` / `Muls` | `Max+Muls` / `Muls` | ✓ |
| 10-12 | `vdiv+vsqrt+vadd` | `Muls+Sqrt+Adds` | `Muls+Sqrt+Adds` | ✓ |
| 13 | `vdiv(lr, b1p_out-1)` | Init 预计算 step_size | Init 预计算 step_size | ✓ |
| 14-15 | `vdiv+vmul` | `Div+Muls` | `Div+Muls` | ✓ |
| 16 | `vadd` | `Add` | `Add` | ✓ |

**预计算等价性说明**：TBE 中 `beta1_power_out`、`beta2_power_out`、`beta_power_out_sub_1`、`step_size` 等均为 scalar broadcast 到 tensor 后逐元素计算。Custom 中在 Init 阶段将其预计算为 scalar 常量，后续通过 `Muls`/`Div` 等指令应用，数学结果完全等价。


## **支持硬件**

| **支持的芯片版本** | **涉及勾选** |
| ------------------ | ------------ |
| Atlas 800I/T A2 | √ |

## **算子约束限制**

* 所有输入张量（var, m, v, grad, max_grad_norm）shape 必须完全相同。
* scalar 输入（beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon）shape 必须为 [1]。
* 不支持广播。
* 仅支持 float16、float32、bfloat16 三种数据类型。
* amsgrad 为 true 时 max_grad_norm 必须提供；为 false 时 max_grad_norm 可为 nullptr。


## **精度标准/性能标准**

| **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
| ------------ | ------------------------ | ------------ |
| 精度标准 | 与 TBE legacy 版本逐元素比对一致 | 历史TBE对标 |
| 性能标准 | 不低于 TBE 版本 | 历史TBE对标 |

## **兼容性分析**

新算子 Ascend C 化，不涉及对外接口的不兼容性分析。

## **关联的 Issue**

暂无

## **文档更新**

本文档

## **类型标签**

* [ ] Bug修复
* [ ] 新特性
* [ ] 性能优化
* [ ] 文档更新
* [x] 其他，请描述：社区任务算子设计文档
