# RmsNormFusionPass

## 融合模式

该规则识别平方、归约均值、epsilon、根与归一化、乘 gamma 的小算子链，替换为标准 RmsNorm。只连接 y 输出，不连接 rstd 输出；归约必须使用 `keep_dims=true`。

下列 16 张图按结构差异组织，每张展示完整原图和融合结果。相同的平方写法、算子别名和可交换输入在同图或正文中说明，不将均值、根、Cast、dtype 的全部组合重复画图。图数不代表注册 pattern 数或已完成上板验证的用例数。

图中 C 是对应分支的 FP32 张量，S 是均值加 epsilon 的结果，RMS=sqrt(S)，RSTD=1/sqrt(S)。有序运算的输入端口标为 0/1。shape `[2,64]` 仅为示例；多轴和动态前缀仍按使用约束判断。

| 局部写法 | 合并方式 |
| --- | --- |
| 平方 Q1/Q2/Q3 | Square(C)、Mul(C,C)、Pow(C,2) 合并标注；Mul 两输入必须同源同端口，Pow 指数必须精确为 2 |
| epsilon E1/E2 | Add 与 AddV2 合并；另一输入为 epsilon 常量。E3 Adds 属性单独见图 9 |
| 归约节点 | ReduceMean/ReduceSum 的 axes 为常量输入；ReduceMeanD/ReduceSumD 的 axes 为属性，二者共用对应图 |
| Div 与 RealDiv | 合并标注；除法端口顺序必须保留 |
| 输入交换 | A2a 的 Mul、Add/AddV2、归一化 Mul、gamma Mul 可分别交换，不为端口互换重复画图 |
| R2/R3 的正根 | Sqrt(S) 也可写成 Pow(S,0.5)，指数必须精确为 0.5 |

**当前精度范围：epsilon 必须大于 0；归一化后降到 FP16 再乘 gamma 的 T2/T4-low 暂不融合。T1 全低精度链、T5 统计量提前降精度链继续拒绝。下文 T2/T4-low 图只展示当前允许的 BF16 形态，不能据此推断 FP16 也支持。**

### 场景一：全 FP32 的六条根与归一化路径

图 1–6 固定 A1（ReduceMean）和二输入 epsilon 加法，完整展开 R1–R6。均值与 epsilon 的其他写法见图 7–9；Cast 布局见图 10–15，可与根路径组合，但必须满足相同的精度与结构守卫。

图 1：R1：Rsqrt(S)，再与 C 相乘。

![rms_norm_fusion_pass_1](../../../docs/zh/figures/rms_norm_fusion_pass_1.png)

图 2：R2：Sqrt(S) 后接 Reciprocal，再与 C 相乘。

![rms_norm_fusion_pass_2](../../../docs/zh/figures/rms_norm_fusion_pass_2.png)

图 3：R3：以 1 为分子除以 sqrt(S)，再与 C 相乘。

![rms_norm_fusion_pass_3](../../../docs/zh/figures/rms_norm_fusion_pass_3.png)

不能将 RMS/1 识别为倒数。

图 4：R4：Pow(S,-0.5)，再与 C 相乘。

![rms_norm_fusion_pass_4](../../../docs/zh/figures/rms_norm_fusion_pass_4.png)

图 5：R5：以 C 为分子，除以 Sqrt(S)。

![rms_norm_fusion_pass_5](../../../docs/zh/figures/rms_norm_fusion_pass_5.png)

不能交换归一化除法的分子与分母。

图 6：R6：以 C 为分子，除以 Pow(S,0.5)。

![rms_norm_fusion_pass_6](../../../docs/zh/figures/rms_norm_fusion_pass_6.png)

### 场景二：均值与 epsilon 节点变化

图 7–9 以 R1 为代表展示新增或减少的节点，不重复六种根路径的相同主链。

图 7：A2a：ReduceSum 后乘精确舍入的 1/N，再走 R1。

![rms_norm_fusion_pass_7](../../../docs/zh/figures/rms_norm_fusion_pass_7.png)

N 是静态归约尾维的元素数。

图 8：A2b：ReduceSum 后除以 N，再走 R1。

![rms_norm_fusion_pass_8](../../../docs/zh/figures/rms_norm_fusion_pass_8.png)

仅允许 Sum/N，不允许 N/Sum。

图 9：E3：通过 Adds 的 value 属性加 epsilon，再走 R1。

![rms_norm_fusion_pass_9](../../../docs/zh/figures/rms_norm_fusion_pass_9.png)

图中不存在额外的 epsilon Tensor 输入。

### 场景三：JD 的两条完整小算子链

两图采用 JD 源码的 Pow(2)、ReduceMean、Add 和 RealDiv 写法。R3 的归一化 Mul 与 gamma Mul 各可交换输入，形成 4 种端口排列；R5 只有 gamma Mul 可交换，形成 2 种。

图 10：JD-R3：共享输入 Cast，Pow(C,2)，ReduceMean，Add，Sqrt，RealDiv(1,RMS)，Mul，Cast，再乘 gamma。

![rms_norm_fusion_pass_10](../../../docs/zh/figures/rms_norm_fusion_pass_10.png)

图中展示 BF16、正 epsilon；FP16 在乘 gamma 前降精度的形态当前保留原图。

图 11：JD-R5：共享输入 Cast，Pow(C,2)，ReduceMean，Add，Sqrt，RealDiv(C,RMS)，Cast，再乘 gamma。

![rms_norm_fusion_pass_11](../../../docs/zh/figures/rms_norm_fusion_pass_11.png)

两条 JD 图均固定 keep_dims=true，不代表已获得 JD 真实模型、输入或完成整网验收。

### 场景四：Cast 与 gamma 的位置

图 12–15 以 R1 为代表，分别保留共享/分支 Cast、乘 gamma 前是否降精度、外部输出 Cast 的区别。T3/T4-fp32 中 L 可为 FP16 或 BF16，gamma 为 FP32；外部输出 Cast 不属于融合候选，原图没有该节点时输出保持 FP32。

T2/T4-low 的右图展示 GE 清理冗余输入 Cast 后的结果：Pass 先从计算分支的 FP32 输入 Cast 回 BF16 再调用 RmsNorm，后续清理往返 Cast。图中的简化不表示保留了原图在乘 gamma 前的舍入点。

图 12：T2：共享输入升精度 Cast，归一化后降到 BF16，再乘 BF16 gamma。

![rms_norm_fusion_pass_12](../../../docs/zh/figures/rms_norm_fusion_pass_12.png)

图 13：T3：共享输入升精度 Cast，归一化和 gamma 乘法均为 FP32。

![rms_norm_fusion_pass_13](../../../docs/zh/figures/rms_norm_fusion_pass_13.png)

图 14：T4-low：平方和归一化分别升至 FP32，归一化后降到 BF16，再乘 BF16 gamma。

![rms_norm_fusion_pass_14](../../../docs/zh/figures/rms_norm_fusion_pass_14.png)

图 15：T4-fp32：平方和归一化分别升至 FP32，归一化和 gamma 乘法均为 FP32。

![rms_norm_fusion_pass_15](../../../docs/zh/figures/rms_norm_fusion_pass_15.png)

### 场景五：gamma 视图适配

图 16：gamma 适配：将 `[1,64]` Reshape 为 `[64]` 后输入 RmsNorm。

![rms_norm_fusion_pass_16](../../../docs/zh/figures/rms_norm_fusion_pass_16.png)

仅调整 gamma 的视图，不改变元素值；目标 shape 由常量提供。

## 使用约束

- x 必须是已知 rank 的 ND 张量，rank 为 1～8；归约轴为非空、无重复的连续尾轴，归约尾维必须为已知正数。多轴归约要求 gamma 与该后缀精确匹配。
- gamma 的 shape 必须静态。右对齐后，非归约前缀必须全为 1，归约尾维与 x 完全一致；必要时 Reshape 为精确归约后缀。不支持一般 batch/sequence 广播或动态 gamma；gamma 的值可以由运行时输入提供。
- A1 可以接受可证明广播的动态非归约前缀。A2a/A2b 要求静态 x，按归约尾维计算 N；只接收与 N 或按常量 dtype 舍入后的 1/N 精确一致的常量，不接受动态计算的 N。
- epsilon 必须是有限、可按 FP32 精确表示的常量或 Adds 属性，且严格大于 0；不能是运行时输入。正零和负零均因已知数值反例拒绝。Pow 指数及 R3 分子 1 均精确检查，不以近似值放行。
- keep_dims 必须为 bool 且为 true；false、缺失或类型错误均拒绝。不支持 K1 的维度恢复链或 K2 的直接广播，即使数学上可恢复等价 shape，也保留原图。
- 仅 G1 参与融合，归一化后再乘 gamma；G0 无 gamma、乘法重结合的 G2/G3 均未启用。
- T0、T3、T4-fp32，以及 BF16 的 T2/T4-low，在其他守卫成立时进入替换检查。FP16 的 T2/T4-low、T1、T5 保留原图；FP32 恒等 Cast 在已验证的输入和归一化后位置可以接受，不代表任意位置的 Cast 都能消除。
- 输出侧 beta（Add/AddV2/Adds，包括经过 Cast 的情形）拒绝。可证明的全 shape 残差 Add/AddV2 留在边界外；带归一化后降精度的候选仍拒绝此类残差。
- 统计中间值不能被图外节点复用，控制边、共享 Cast 和执行流必须满足闭包及边界约束；输出 shape/dtype/format 必须与原图一致。
- 替换图经过 GeUtils::InferShape、输出契约检查和 CheckNodeSupportOnAicore；失败则保留原图。结构检查不能代替精度 2.0 回归；图册不构成全组合精度或性能通过声明。

## 支持的型号

仅 A5、MC62（1952）、A6 进入融合检查，使用公共 CheckNpuArch 判断 3510/5102/9201/9202 架构，随后检查目标 RmsNorm 的支持性。已有上板证据来自 A5，MC62/A6 的使能范围不表示已完成设备验收。
