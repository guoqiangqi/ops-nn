## 1. **需求背景**

### **1.1需求来源**

### **1.2 背景介绍**

### **1.2.1 apply_adam_w算子实现优化**

基于历史TBE算子进行Ascend C算子进行开发。

apply_adam_w的TBE算子实现和算子原型以及信息库实现路径如下：

1.kernel 实现：

/usr/local/Ascend/cann-8.5.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/apply_adam_w.py

2.算子原型库：
/usr/local/Ascend/cann-8.5.0/opp/built-in/op_proto/inc/apply_adam_w.h

3.算子信息库：

/usr/local/Ascend/cann-8.5.0/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b/ops_legacy/apply_adam_w.json

### **1.2.2apply_adam_w算子实现分析**

计算公式：
$$
\begin{aligned}
g_t &= 
\begin{cases} 
-g_t & \text{if maximize = true} \\
g_t & \text{if maximize = false} 
\end{cases} \\[10pt]

m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\[10pt]

v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\[10pt]

\beta_1^t &= \beta_1^{t-1} \times \beta_1 \\[10pt]

\beta_2^t &= \beta_2^{t-1} \times \beta_2 \\[10pt]

v_t &= 
\begin{cases} 
\max(\text{maxGradNorm}, v_t) & \text{if amsgrad = true} \\
v_t & \text{if amsgrad = false} 
\end{cases} \\[10pt]

\hat{m}_t &= \frac{m_t}{1 - \beta_1^t} \\[10pt]

\hat{v}_t &= \frac{v_t}{1 - \beta_2^t} \\[10pt]

\theta_{t+1} &= \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t - \eta \cdot \lambda \cdot \theta_{t-1}
\end{aligned}
$$
①支持数据类型和格式：float32、float16、bfloat16

②TBE算子实现过程：

​	appy_adam_w的TBE算子实现主要包含：apply_adam_w主函数、apply_adam_w_compute计算函数以及调用_output_m_compute、_output_v_compute、 _var_t_compute、_gt_compute等子计算函数。

​	apply_adam_w负责完成准备阶段工作。获取输入数据，进行创建变量、组合tensor字典、数据广播等初始化操作，并判断是否开启了 AMSGrad 变体（`amsgrad=True` or False）时，是否在输入字典或列表中追加data_max_grad_norm字段，之后调用apply_adam_w_compute进行计算，返回计算结果。

​	apply_adam_w_compute负责主要计算功能，主要步骤包括在计算前广播相关标量数据，调用子函数执行一阶和二阶动量计算以及权重衰减，更新 $\beta$ 幂次、变体分支处理、分母denom计算以及更新步长，并返回追加后的计算值。
​	apply_adam_w_compute函数实现过程如下：获取输入数据后通过先后调用gt_compute、_output_m_compute、_output_v_compute、 _var_t_compute子计算函数，并将最终结果返回至apply_adam_w_compute做后的处理，再将结果返回至apply_adam_w主函数。

函数详细功能如下：

**`apply_adam_w` & `apply_adam_w_compute`**

- 输入占位符构建： 首先，入口函数 `apply_adam_w` 会根据输入字典解析数据类型（如 float16/float32）和形状，并为所有的 Tensor（var, m, v, grad, max_grad_norm）以及标量（beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon）创建 `tvm.placeholder`
- 标量广播 (Broadcast)： 在主计算函数 `apply_adam_w_compute` 的初期，将需要与高维 Tensor 直接进行加减乘除运算的标量（如 `epsilon`, `lr`）通过 `tbe.broadcast` 广播到与 `var` 相同的形状（`shape_var`），以满足后续向量运算对齐的要求

**gt_compute功能**

​	根据算子的 `maximize` 属性，决定优化的方向

- 如果 `maximize` 为 `True`（最大化目标函数），则梯度方向取反：`gt = grad * (-1)`
- 如果为 `False`（常规的梯度下降），则：`gt = grad * 1`

**`_output_m_compute` 函数功能**

- 将标量 `beta1` 广播到 Tensor 形状
- 计算 $m \cdot \beta_1$ (`tbe.vmul`)
- 计算 $\beta_1 + (-1)$ (`tbe.vadds`)
- 计算 $(\beta_1 - 1) \cdot gt$ (`tbe.vmul`)
- 两部分相减得到最终的 `m_out` (`tbe.vsub`)

**`_output_v_compute` 函数功能**

- 将 `beta2` 广播
- 计算 $v \cdot \beta_2$
- 计算 $\beta_2 + (-1)$
- 将 $\beta_2 - 1$ 先乘一次 $gt$，再乘一次 $gt$ 来实现乘以 $gt^2$ 的效果
- 两部分相减得到 `v_out`

**`_var_t_compute` 函数功能**

- 计算 $-lr \cdot weight\_decay$ (`tbe.vmuls`, `tbe.vmul`)
- 计算 $1 + (-lr \cdot weight\_decay)$ (`tbe.vadds`)
- 与原本的变量 `var` 相乘得到衰减后的变量 `var_t`

**返回 apply_adam_w_compute**

- **更新 $\beta$ 幂次：**
  - $\beta_{1\_power\_out} = \beta_{1\_power} \cdot \beta_1$
  - $\beta_{2\_power\_out} = \beta_{2\_power} \cdot \beta_2$
- **处理 `amsgrad` 逻辑：**
  - 如果 `amsgrad` 为 `True`，则会引入 `max_grad_norm` 参与计算，取 `max_grad_norm` 和当前 `v_out` 的最大值：`max_grad_norm_out = max(max_grad_norm, v_out)`，并取其相反数赋给 `v_t_left`。
  - 如果 `amsgrad` 为 `False`，则直接取 `v_out` 的相反数赋给 `v_t_left`。
- **计算分母 (denom)：**
  - 这里为了避免除以负数，代码逻辑是将负的 `v_out` 除以负的 $(\beta_2\_power\_out - 1)$，即 `v_t = v_t_left / (beta2_power_out - 1)`。
  - 开平方并加上 $\epsilon$：$denom = \sqrt{v\_t} + \epsilon$。
- **计算步长并更新 var：**
  - 步长 $step\_size = lr / (\beta_{1\_power\_out} - 1)$。
  - 计算变化量：$(m\_out / denom) \cdot step\_size$。
  - 最终结果：$var\_out = var\_t + 变化量$。

**返回apply_adam_w输出**

③TBE代码实现整体流程如图1.2.2

![TBE Variable Momentum-2026-04-08-142729](C:\Users\86188\Desktop\Ascend开发文档\ApplyAdamW\TBE Variable Momentum-2026-04-08-142729.png) 

​                                                       			图 1.2.2 .1apply_adam_w TBE算子整体实现流程图

## **2.需求分析**

### **2.1外部组件依赖**

不涉及外部组件依赖。

### **2.2内部组件依赖**

支持aclnn调用

（一）功能实现要求

1、与原 TBE 算子核心功能完全对齐，支持原算子对应的所有数据类型、数据格式；暂无需支持 int64、double 数据类型，暂无需支持广播操作。

2、必须实现算子泛化功能，满足各类合法输入场景的计算需求。

（二）性能要求

1.算子整体性能需与原 TBE 实现算子持平；

2.暂仅要求所有核参与计算场景下，性能不低于原 TBE 算子的 95%。

3.如小shape无法达标（10us以下场景相差3us），提供性能仿真图和分析结论证明Ascend C实现与TBE完全一致或优于TBE实现。

（三）精度要求

算子计算精度需满足AscendOpTest工具默认阈值。

 

## **2.3需求模块设计**

#### **2.3.1算子原型**

| **参数名**    | **输入/输出**     | **描述**                                                     | **数据类型**               | **数据格式 ** |
| ------------- | ----------------- | ------------------------------------------------------------ | -------------------------- | ------------- |
| var           | 计算输入/计算输出 | 待计算的权重输入同时也是输出，公式中的theta                  | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| m             | 计算输入/计算输出 | adamw优化器中m参数，公式中的m                                | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| v             | 计算输入/计算输出 | adamw优化器中v参数，公式中的v                                | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| beta1_power   | 计算输入          | beta1^(t-1)参数                                              | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| beta2_power   | 计算输入          | beta2^(t-1)参数                                              | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| lr            | 计算输入          | 学习率，公式中的eta                                          | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| weight_decay  | 计算输入          | 权重衰减系数                                                 | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| beta1         | 计算输入          | beta1参数。                                                  | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| beta2         | 计算输入          | beta2参数。                                                  | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| epsilon       | 计算输入          | 分母防除零微小常数 $\epsilon$                                | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| grad          | 计算输入          | 梯度数据                                                     | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| max_grad_norm | 计算输入 (可选)   | 最大梯度范数参数（仅当 amsgrad 为 True 时作为可选输入）      | FLOAT16, FLOAT32, BFLOAT16 | ND            |
| amsgrad       | 属性输入          | 核心属性，决定是否使用AMSGrad优化算法分支                    | BOOL                       | -             |
| maximize      | 属性输入          | 核心属性，决定优化方向（True为梯度上升，False为常规梯度下降） | BOOL                       | -             |

2）Ascend算子相关约束：

- 输入张量的数据类型应保持一致，数据类型支持FLOAT16、BFLOAT16、FLOAT32。
- 输入张量beta1Power、beta2Power、lr、weightDecay、beta1、beta2、eps的shape大小应为1。
- 输入布尔值maximize为true时，maxGradNormOptional参数必选且数据类型和shape应与varRef一致。
- 确定性计算：
  
   aclnnApplyAdamW默认确定性实现

## **3. 需求详细设计**

### **3.1使能方式**

| 上层架构         | 涉及的架构勾选 |
| ---------------- | -------------- |
| TF训练/推理      |                |
| Pytorch训练/推理 |                |
| ATC推理          |                |
| Aclnn调用        | √              |
| OPAT调优         |                |
| SGAT子图切分     |                |

## **3.2需求总体设计**

### **3.2.1 host侧实现**

apply_adam_w算子开发任务文档中明确要求不必支持广播、int64和double类型的数据、因此本次算子设计并不考虑广播操作的影响。在 Host 侧的核心任务是实现高效的内存调度与数据切分（Tiling）。针对apply_adam_w算子的计算特性，Host 侧代码需动态获取硬件规格与输入数据属性，通过合理的统一缓冲区（UB）划分与多核（AI Core）负载均衡策略，计算出最优的切分参数，并下发至 Device 侧执行。

1）本算子采用基于数据量自适应的大小核负载均衡策略。由于硬件底层的 DMA 数据搬运受限于 32 Bytes 对齐规则，算子的分核调度均以 32 Bytes 为最小分配粒度。具体的分配逻辑如下：

系统首先预估单次完整的数据搬运块大小（tileDataNum）。如果算子接收到的总数据量极小，甚至不足以填满一个基础的数据切块，仅启动 1 个 AI Core 完成所有工作，从而避免多核启动和上下文切换带来的额外性能开销。

对于数据较多的情况，首先会将数据的总字节数向 32 Bytes 向上取整对齐，并折算为总数据块数（totalBlockNum）。实际启动的 AI Core 数量（coreNum）将取“硬件最大可用核数”与“总数据块数”中的较小值，确保没有核心处于空载状态。

2）大小核分配

当总数据块数无法被激活的物理核数完美整除时，系统执行大小核分配算法。首先通过整除运算得出每个核心应分担的基础块数（everyCoreInputBlockNum），然后通过取余运算得出多余的尾块数（tailBlockNum）。系统将前 tailBlockNum 个核心定义为大核，在基础块数上额外多分配 1 个数据块,剩余的核心定义为小核，仅处理基础块数的数据。

3）数据分块和内存优化策略

充分利用统一缓冲空间（UB）。为了在计算时掩盖数据搬运的耗时，输入变量与输出变量需要分配双缓冲空间。根据输入数据的精度类型和硬件的特性决定 UB 的逻辑切分份数，决定ubdataNumber数值。

BF16 场景：910b不支持BF16直接输入计算，Host 侧需提前为 kernel 侧的 Cast 精度转换指令预留出缓冲区用于精度转换和计算。

在确定了切分份数后，Host 侧将全局 UB 容量按 32 Bytes 进行基础块折算，并均分给各个逻辑缓冲区，得出单个缓冲区所能容纳的最大 32B 块数（tileBlockNum）。随后，根据具体数据类型的字节长度，将该块数转换为单次 Vector 引擎可处理的实际元素个数（tileDataNum）。

最终会结合前述的大小核任务量，利用该元素个数计算出各个核心需要完整执行的循环次数，以及最后一次循环需要处理的尾块数据量（TailDataNum），将其封装进 Tiling 结构体中。

4）tilingkey规划策略

暂无。

### **3.2.2 kernel侧实现**

Ascend C Kernel 侧的设计严格对齐 TBE 源码的处理流程，主要包括Init（）和process（）两个阶段。Init（）过程主要用于初始化相关参数变量，初始化缓冲区管理进程。process（）过程包括 CopyIn -> Compute -> CopyOut 的标准流水线架构完成数据处理。

1）Init()负责初始化host侧传入的tiling结构体，获取切分后的tiling结构体中的属性用于初始化coreDataNum、tileNum和tailDataNum等参数，并且根据大核和小核的划分策略，获取正确的globalBufferIndex。初始化缓冲区队列，输入数据精度为bfloat16类型时需要额外申请缓冲区用于保存float32的数据。

初始化申请输入tensor队列和缓冲区，获取输入scalar数据，并进行基础计算。

2）Process（）负责数据搬运和计算部分。

CopyIn将数据从GlobalMemery搬入LocalMemery预先申请好的空间内,若AMSGRAD为True,则申请新队列，追加新输入maxGradNormLocal。

Copmute计算过程：

对输入的tensor数据进行精度类型判断，若为bfloat16类型则将输入tensor类型数据转换为float类型进行计算。

判断AMSGRAD是否为True，从队列中获取输入maxGradNormLocal。

执行ComputeCore()计算函数，详细计算过程参考流程图3.2.2.1。

返回计算结果，若为bfloat16类型则将输入tensor类型数据转换为float类型进行计算。

CopyOut()将数据从LocalMemery搬运至GlobalMemery，并且释放空间。

3）Ascend C kernel侧实现流程图如下：

![bfloat16 to float32 Compute-2026-04-09-125333](C:\Users\86188\Desktop\Ascend开发文档\ApplyAdamW\bfloat16 to float32 Compute-2026-04-09-125333.png)

​										             		 图 3.2.2.1 kernel侧计算流程图

4）AscendC实现流程图与TBE流程图存在的差异点和原因
910b并不支持bfloat16直接作为输入，因此需要将bfloat16转换成float32进行计算。

AI Core处理采用SIMD，不需要将标量数据进行广播成与var相同的shape，标量数据存于寄存器中进行循环计算。

### **3.3 支持硬件**

适配硬件：Atlas A2 训练系列产品

### **3.4 算子约束限制**

暂无需支持 int64、double 数据类型，暂无需支持广播操作。

输入输出必须保存相同shape和dtype。

## **5.可维可测分析**

### **5.1 精度/性能标准**

| 验收标准 | 描述（不涉及说明原因）              | 标准来源 |
| -------- | ----------------------------------- | -------- |
| 精度标准 | 与TBE版本保持一致                   |          |
| 性能标准 | 算子整体性能需与原 TBE 实现算子持平 |          |

### **5.2兼容性分析**

新算子、暂不考虑兼容性