# RmsNormFusionPass

## 融合模式

该融合规则从乘 gamma 的 Mul 回溯平方、均值、epsilon、开方及归一化节点，将满足守卫的完整小算子链替换为 RmsNorm。只连接 y 输出，不连接 rstd 输出。

图中的左右两侧分别为原始图和替换后的图；箭头上的 0/1 表示有序运算的输入端口。C 表示相应分支的 FP32 输入，S 表示均值加 epsilon 的结果，RMS=sqrt(S)，RSTD=1/sqrt(S)。所有主图固定为 G1（归一化后乘 gamma）和 K0（keep_dims=true），均展开实际节点、常量、分支与 Cast，不以模块框替代计算链。

**当前精度限制：T2 和带归一化后降精度的 T4 仍可能被当前实现融合，但 FP16 已有精度 2.0 失败记录，拒绝保护尚未补齐。对应图片记录当前替换行为，不表示这些路径已经通过精度验收。T1 全低精度链、T5 统计量提前降精度链继续拒绝，G0/G2/G3 未启用。**

### 图的分组与合并规则

参照仓库其他融合规则文档，真正增加节点或改变连线的路径分开画；可替换的局部写法在同图标注。

| 维度 | 单独绘制的路径 | 同图合并的写法 |
| --- | --- | --- |
| 平方 Q | 图中显式标注平方节点 | Square(C)、Mul(C,C)、Pow(C,2)，后者的 2 必须是精确常量 |
| 均值 A | A1 ReduceMean；A2a ReduceSum 后乘 1/N；A2b ReduceSum 后除 N | ReduceMeanD/ReduceSumD 的 axes 为属性；非 D 版本的 axes 为常量输入 |
| epsilon E | E1/E2 二输入加法；E3 一输入 Adds 属性 | Add 与 AddV2 |
| 根与归一化 R | R1 Rsqrt；R2 Sqrt→Reciprocal；R3 Sqrt→1/RMS；R4 Pow(-0.5)；R5 x/Sqrt；R6 x/Pow(0.5) | Div 与 RealDiv；R2/R3 的正根也可由 Pow(S,0.5) 产生 |
| Cast 与 gamma | T0；T2；T3；T4-low；T4-fp32，见下表 | FP16/BF16 以 L 表示；T4 两类用于区分是否在乘 gamma 前降精度 |
| 输入交换 | 不重复生成只有端口顺序不同的图片 | A2a 的 Mul、epsilon Add/AddV2、归一化 Mul、gamma Mul 各自可交换；所有除法都不可交换 |

主图共 **180 张 = 3 种均值 × 2 种 epsilon 拓扑 × 6 条根路径 × 5 种 Cast/gamma 布局**；另有 7 张完整链补图，说明 K1/K2 和 gamma Reshape，共 **187 张**。这是按上述合并规则整理的图册数量，不是独立注册 pattern 数，也不是全部输入形状或测试配置的数量。

2592 个既有主机配置为 `3Q × 3A × 3E × 6R × 16 swaps`，固定 T0/K0/G1；平方变体、Add/AddV2 和端口交换按表中规则落到前 36 张图。16 种尾部结构只描述归一化节点、归一化后 Cast 和 gamma 端口，不包含上游全部节点，不能作为整套图的数量。

| 布局 | 原始图与替换边界 | 图号 |
| --- | --- | --- |
| T0 | 全 FP32，gamma 与输出为 FP32 | 1–36 |
| T2 | 共享输入 Cast 到 FP32；归一化后 Cast 回 L，再乘 L gamma。右图为 GE 消除输入往返 Cast 后的形态 | 37–72 |
| T3 | 共享输入 Cast 到 FP32；归一化与 gamma 乘法均为 FP32；末尾 Cast 在匹配边界外，原样保留 | 73–108 |
| T4-low | 平方与归一化各有一个同源 Cast 到 FP32；归一化后 Cast 回 L，再乘 L gamma，存在已知 FP16 精度风险 | 109–144 |
| T4-fp32 | 两条同源输入 Cast；归一化和 gamma 均为 FP32，外部输出 Cast 保留。此名称是图册对 T4 的细分，不是新增设计模式 | 145–180 |

T3/T4-fp32 图中的外部输出 Cast 不属于融合候选；原图没有该外部 Cast 时，融合主体相同，输出保持 FP32。T2/T4-low 实际替换会先从计算分支的 FP32 输入 Cast 回 L，再调用 RmsNorm；右图展示后续 GE 去掉冗余输入 Cast 的结果。这一输入 Cast 清理不能保持原图在乘 gamma 前的低精度舍入点。

### T0 的完整链组合

#### T0 / A1 / E1-E2

图 1：T0 / A1 / E1-E2 / R1（Rsqrt 后乘 x）

![图 1：T0 / A1 / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_1.png)

图 2：T0 / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 2：T0 / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_2.png)

图 3：T0 / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 3：T0 / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_3.png)

图 4：T0 / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 4：T0 / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_4.png)

图 5：T0 / A1 / E1-E2 / R5（x/Sqrt）

![图 5：T0 / A1 / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_5.png)

图 6：T0 / A1 / E1-E2 / R6（x/Pow(0.5)）

![图 6：T0 / A1 / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_6.png)

#### T0 / A1 / E3

图 7：T0 / A1 / E3 / R1（Rsqrt 后乘 x）

![图 7：T0 / A1 / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_7.png)

图 8：T0 / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 8：T0 / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_8.png)

图 9：T0 / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 9：T0 / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_9.png)

图 10：T0 / A1 / E3 / R4（Pow(-0.5) 后乘 x）

![图 10：T0 / A1 / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_10.png)

图 11：T0 / A1 / E3 / R5（x/Sqrt）

![图 11：T0 / A1 / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_11.png)

图 12：T0 / A1 / E3 / R6（x/Pow(0.5)）

![图 12：T0 / A1 / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_12.png)

#### T0 / A2a / E1-E2

图 13：T0 / A2a / E1-E2 / R1（Rsqrt 后乘 x）

![图 13：T0 / A2a / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_13.png)

图 14：T0 / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 14：T0 / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_14.png)

图 15：T0 / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 15：T0 / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_15.png)

图 16：T0 / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 16：T0 / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_16.png)

图 17：T0 / A2a / E1-E2 / R5（x/Sqrt）

![图 17：T0 / A2a / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_17.png)

图 18：T0 / A2a / E1-E2 / R6（x/Pow(0.5)）

![图 18：T0 / A2a / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_18.png)

#### T0 / A2a / E3

图 19：T0 / A2a / E3 / R1（Rsqrt 后乘 x）

![图 19：T0 / A2a / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_19.png)

图 20：T0 / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 20：T0 / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_20.png)

图 21：T0 / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 21：T0 / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_21.png)

图 22：T0 / A2a / E3 / R4（Pow(-0.5) 后乘 x）

![图 22：T0 / A2a / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_22.png)

图 23：T0 / A2a / E3 / R5（x/Sqrt）

![图 23：T0 / A2a / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_23.png)

图 24：T0 / A2a / E3 / R6（x/Pow(0.5)）

![图 24：T0 / A2a / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_24.png)

#### T0 / A2b / E1-E2

图 25：T0 / A2b / E1-E2 / R1（Rsqrt 后乘 x）

![图 25：T0 / A2b / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_25.png)

图 26：T0 / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 26：T0 / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_26.png)

图 27：T0 / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 27：T0 / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_27.png)

图 28：T0 / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 28：T0 / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_28.png)

图 29：T0 / A2b / E1-E2 / R5（x/Sqrt）

![图 29：T0 / A2b / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_29.png)

图 30：T0 / A2b / E1-E2 / R6（x/Pow(0.5)）

![图 30：T0 / A2b / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_30.png)

#### T0 / A2b / E3

图 31：T0 / A2b / E3 / R1（Rsqrt 后乘 x）

![图 31：T0 / A2b / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_31.png)

图 32：T0 / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 32：T0 / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_32.png)

图 33：T0 / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 33：T0 / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_33.png)

图 34：T0 / A2b / E3 / R4（Pow(-0.5) 后乘 x）

![图 34：T0 / A2b / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_34.png)

图 35：T0 / A2b / E3 / R5（x/Sqrt）

![图 35：T0 / A2b / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_35.png)

图 36：T0 / A2b / E3 / R6（x/Pow(0.5)）

![图 36：T0 / A2b / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_36.png)

### T2 的完整链组合

本组展示当前代码的替换行为；FP16 已复现精度失败，不能按精度验收通过使用。

#### T2 / A1 / E1-E2

图 37：T2 / A1 / E1-E2 / R1（Rsqrt 后乘 x）

![图 37：T2 / A1 / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_37.png)

图 38：T2 / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 38：T2 / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_38.png)

图 39：T2 / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 39：T2 / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_39.png)

图 40：T2 / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 40：T2 / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_40.png)

图 41：T2 / A1 / E1-E2 / R5（x/Sqrt）

![图 41：T2 / A1 / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_41.png)

图 42：T2 / A1 / E1-E2 / R6（x/Pow(0.5)）

![图 42：T2 / A1 / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_42.png)

#### T2 / A1 / E3

图 43：T2 / A1 / E3 / R1（Rsqrt 后乘 x）

![图 43：T2 / A1 / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_43.png)

图 44：T2 / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 44：T2 / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_44.png)

图 45：T2 / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 45：T2 / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_45.png)

图 46：T2 / A1 / E3 / R4（Pow(-0.5) 后乘 x）

![图 46：T2 / A1 / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_46.png)

图 47：T2 / A1 / E3 / R5（x/Sqrt）

![图 47：T2 / A1 / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_47.png)

图 48：T2 / A1 / E3 / R6（x/Pow(0.5)）

![图 48：T2 / A1 / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_48.png)

#### T2 / A2a / E1-E2

图 49：T2 / A2a / E1-E2 / R1（Rsqrt 后乘 x）

![图 49：T2 / A2a / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_49.png)

图 50：T2 / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 50：T2 / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_50.png)

图 51：T2 / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 51：T2 / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_51.png)

图 52：T2 / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 52：T2 / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_52.png)

图 53：T2 / A2a / E1-E2 / R5（x/Sqrt）

![图 53：T2 / A2a / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_53.png)

图 54：T2 / A2a / E1-E2 / R6（x/Pow(0.5)）

![图 54：T2 / A2a / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_54.png)

#### T2 / A2a / E3

图 55：T2 / A2a / E3 / R1（Rsqrt 后乘 x）

![图 55：T2 / A2a / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_55.png)

图 56：T2 / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 56：T2 / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_56.png)

图 57：T2 / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 57：T2 / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_57.png)

图 58：T2 / A2a / E3 / R4（Pow(-0.5) 后乘 x）

![图 58：T2 / A2a / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_58.png)

图 59：T2 / A2a / E3 / R5（x/Sqrt）

![图 59：T2 / A2a / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_59.png)

图 60：T2 / A2a / E3 / R6（x/Pow(0.5)）

![图 60：T2 / A2a / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_60.png)

#### T2 / A2b / E1-E2

图 61：T2 / A2b / E1-E2 / R1（Rsqrt 后乘 x）

![图 61：T2 / A2b / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_61.png)

图 62：T2 / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 62：T2 / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_62.png)

图 63：T2 / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 63：T2 / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_63.png)

图 64：T2 / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 64：T2 / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_64.png)

图 65：T2 / A2b / E1-E2 / R5（x/Sqrt）

![图 65：T2 / A2b / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_65.png)

图 66：T2 / A2b / E1-E2 / R6（x/Pow(0.5)）

![图 66：T2 / A2b / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_66.png)

#### T2 / A2b / E3

图 67：T2 / A2b / E3 / R1（Rsqrt 后乘 x）

![图 67：T2 / A2b / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_67.png)

图 68：T2 / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 68：T2 / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_68.png)

图 69：T2 / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 69：T2 / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_69.png)

图 70：T2 / A2b / E3 / R4（Pow(-0.5) 后乘 x）

![图 70：T2 / A2b / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_70.png)

图 71：T2 / A2b / E3 / R5（x/Sqrt）

![图 71：T2 / A2b / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_71.png)

图 72：T2 / A2b / E3 / R6（x/Pow(0.5)）

![图 72：T2 / A2b / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_72.png)

### T3 的完整链组合

#### T3 / A1 / E1-E2

图 73：T3 / A1 / E1-E2 / R1（Rsqrt 后乘 x）

![图 73：T3 / A1 / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_73.png)

图 74：T3 / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 74：T3 / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_74.png)

图 75：T3 / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 75：T3 / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_75.png)

图 76：T3 / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 76：T3 / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_76.png)

图 77：T3 / A1 / E1-E2 / R5（x/Sqrt）

![图 77：T3 / A1 / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_77.png)

图 78：T3 / A1 / E1-E2 / R6（x/Pow(0.5)）

![图 78：T3 / A1 / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_78.png)

#### T3 / A1 / E3

图 79：T3 / A1 / E3 / R1（Rsqrt 后乘 x）

![图 79：T3 / A1 / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_79.png)

图 80：T3 / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 80：T3 / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_80.png)

图 81：T3 / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 81：T3 / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_81.png)

图 82：T3 / A1 / E3 / R4（Pow(-0.5) 后乘 x）

![图 82：T3 / A1 / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_82.png)

图 83：T3 / A1 / E3 / R5（x/Sqrt）

![图 83：T3 / A1 / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_83.png)

图 84：T3 / A1 / E3 / R6（x/Pow(0.5)）

![图 84：T3 / A1 / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_84.png)

#### T3 / A2a / E1-E2

图 85：T3 / A2a / E1-E2 / R1（Rsqrt 后乘 x）

![图 85：T3 / A2a / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_85.png)

图 86：T3 / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 86：T3 / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_86.png)

图 87：T3 / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 87：T3 / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_87.png)

图 88：T3 / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 88：T3 / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_88.png)

图 89：T3 / A2a / E1-E2 / R5（x/Sqrt）

![图 89：T3 / A2a / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_89.png)

图 90：T3 / A2a / E1-E2 / R6（x/Pow(0.5)）

![图 90：T3 / A2a / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_90.png)

#### T3 / A2a / E3

图 91：T3 / A2a / E3 / R1（Rsqrt 后乘 x）

![图 91：T3 / A2a / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_91.png)

图 92：T3 / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 92：T3 / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_92.png)

图 93：T3 / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 93：T3 / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_93.png)

图 94：T3 / A2a / E3 / R4（Pow(-0.5) 后乘 x）

![图 94：T3 / A2a / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_94.png)

图 95：T3 / A2a / E3 / R5（x/Sqrt）

![图 95：T3 / A2a / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_95.png)

图 96：T3 / A2a / E3 / R6（x/Pow(0.5)）

![图 96：T3 / A2a / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_96.png)

#### T3 / A2b / E1-E2

图 97：T3 / A2b / E1-E2 / R1（Rsqrt 后乘 x）

![图 97：T3 / A2b / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_97.png)

图 98：T3 / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 98：T3 / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_98.png)

图 99：T3 / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 99：T3 / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_99.png)

图 100：T3 / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 100：T3 / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_100.png)

图 101：T3 / A2b / E1-E2 / R5（x/Sqrt）

![图 101：T3 / A2b / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_101.png)

图 102：T3 / A2b / E1-E2 / R6（x/Pow(0.5)）

![图 102：T3 / A2b / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_102.png)

#### T3 / A2b / E3

图 103：T3 / A2b / E3 / R1（Rsqrt 后乘 x）

![图 103：T3 / A2b / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_103.png)

图 104：T3 / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 104：T3 / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_104.png)

图 105：T3 / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 105：T3 / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_105.png)

图 106：T3 / A2b / E3 / R4（Pow(-0.5) 后乘 x）

![图 106：T3 / A2b / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_106.png)

图 107：T3 / A2b / E3 / R5（x/Sqrt）

![图 107：T3 / A2b / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_107.png)

图 108：T3 / A2b / E3 / R6（x/Pow(0.5)）

![图 108：T3 / A2b / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_108.png)

### T4-low 的完整链组合

本组展示当前代码的替换行为；FP16 已复现精度失败，不能按精度验收通过使用。

#### T4-low / A1 / E1-E2

图 109：T4-low / A1 / E1-E2 / R1（Rsqrt 后乘 x）

![图 109：T4-low / A1 / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_109.png)

图 110：T4-low / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 110：T4-low / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_110.png)

图 111：T4-low / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 111：T4-low / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_111.png)

图 112：T4-low / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 112：T4-low / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_112.png)

图 113：T4-low / A1 / E1-E2 / R5（x/Sqrt）

![图 113：T4-low / A1 / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_113.png)

图 114：T4-low / A1 / E1-E2 / R6（x/Pow(0.5)）

![图 114：T4-low / A1 / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_114.png)

#### T4-low / A1 / E3

图 115：T4-low / A1 / E3 / R1（Rsqrt 后乘 x）

![图 115：T4-low / A1 / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_115.png)

图 116：T4-low / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 116：T4-low / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_116.png)

图 117：T4-low / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 117：T4-low / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_117.png)

图 118：T4-low / A1 / E3 / R4（Pow(-0.5) 后乘 x）

![图 118：T4-low / A1 / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_118.png)

图 119：T4-low / A1 / E3 / R5（x/Sqrt）

![图 119：T4-low / A1 / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_119.png)

图 120：T4-low / A1 / E3 / R6（x/Pow(0.5)）

![图 120：T4-low / A1 / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_120.png)

#### T4-low / A2a / E1-E2

图 121：T4-low / A2a / E1-E2 / R1（Rsqrt 后乘 x）

![图 121：T4-low / A2a / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_121.png)

图 122：T4-low / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 122：T4-low / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_122.png)

图 123：T4-low / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 123：T4-low / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_123.png)

图 124：T4-low / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 124：T4-low / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_124.png)

图 125：T4-low / A2a / E1-E2 / R5（x/Sqrt）

![图 125：T4-low / A2a / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_125.png)

图 126：T4-low / A2a / E1-E2 / R6（x/Pow(0.5)）

![图 126：T4-low / A2a / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_126.png)

#### T4-low / A2a / E3

图 127：T4-low / A2a / E3 / R1（Rsqrt 后乘 x）

![图 127：T4-low / A2a / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_127.png)

图 128：T4-low / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 128：T4-low / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_128.png)

图 129：T4-low / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 129：T4-low / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_129.png)

图 130：T4-low / A2a / E3 / R4（Pow(-0.5) 后乘 x）

![图 130：T4-low / A2a / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_130.png)

图 131：T4-low / A2a / E3 / R5（x/Sqrt）

![图 131：T4-low / A2a / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_131.png)

图 132：T4-low / A2a / E3 / R6（x/Pow(0.5)）

![图 132：T4-low / A2a / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_132.png)

#### T4-low / A2b / E1-E2

图 133：T4-low / A2b / E1-E2 / R1（Rsqrt 后乘 x）

![图 133：T4-low / A2b / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_133.png)

图 134：T4-low / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 134：T4-low / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_134.png)

图 135：T4-low / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 135：T4-low / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_135.png)

图 136：T4-low / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 136：T4-low / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_136.png)

图 137：T4-low / A2b / E1-E2 / R5（x/Sqrt）

![图 137：T4-low / A2b / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_137.png)

图 138：T4-low / A2b / E1-E2 / R6（x/Pow(0.5)）

![图 138：T4-low / A2b / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_138.png)

#### T4-low / A2b / E3

图 139：T4-low / A2b / E3 / R1（Rsqrt 后乘 x）

![图 139：T4-low / A2b / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_139.png)

图 140：T4-low / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 140：T4-low / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_140.png)

图 141：T4-low / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 141：T4-low / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_141.png)

图 142：T4-low / A2b / E3 / R4（Pow(-0.5) 后乘 x）

![图 142：T4-low / A2b / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_142.png)

图 143：T4-low / A2b / E3 / R5（x/Sqrt）

![图 143：T4-low / A2b / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_143.png)

图 144：T4-low / A2b / E3 / R6（x/Pow(0.5)）

![图 144：T4-low / A2b / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_144.png)

### T4-fp32 的完整链组合

#### T4-fp32 / A1 / E1-E2

图 145：T4-fp32 / A1 / E1-E2 / R1（Rsqrt 后乘 x）

![图 145：T4-fp32 / A1 / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_145.png)

图 146：T4-fp32 / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 146：T4-fp32 / A1 / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_146.png)

图 147：T4-fp32 / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 147：T4-fp32 / A1 / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_147.png)

图 148：T4-fp32 / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 148：T4-fp32 / A1 / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_148.png)

图 149：T4-fp32 / A1 / E1-E2 / R5（x/Sqrt）

![图 149：T4-fp32 / A1 / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_149.png)

图 150：T4-fp32 / A1 / E1-E2 / R6（x/Pow(0.5)）

![图 150：T4-fp32 / A1 / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_150.png)

#### T4-fp32 / A1 / E3

图 151：T4-fp32 / A1 / E3 / R1（Rsqrt 后乘 x）

![图 151：T4-fp32 / A1 / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_151.png)

图 152：T4-fp32 / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 152：T4-fp32 / A1 / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_152.png)

图 153：T4-fp32 / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 153：T4-fp32 / A1 / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_153.png)

图 154：T4-fp32 / A1 / E3 / R4（Pow(-0.5) 后乘 x）

![图 154：T4-fp32 / A1 / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_154.png)

图 155：T4-fp32 / A1 / E3 / R5（x/Sqrt）

![图 155：T4-fp32 / A1 / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_155.png)

图 156：T4-fp32 / A1 / E3 / R6（x/Pow(0.5)）

![图 156：T4-fp32 / A1 / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_156.png)

#### T4-fp32 / A2a / E1-E2

图 157：T4-fp32 / A2a / E1-E2 / R1（Rsqrt 后乘 x）

![图 157：T4-fp32 / A2a / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_157.png)

图 158：T4-fp32 / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 158：T4-fp32 / A2a / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_158.png)

图 159：T4-fp32 / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 159：T4-fp32 / A2a / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_159.png)

图 160：T4-fp32 / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 160：T4-fp32 / A2a / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_160.png)

图 161：T4-fp32 / A2a / E1-E2 / R5（x/Sqrt）

![图 161：T4-fp32 / A2a / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_161.png)

图 162：T4-fp32 / A2a / E1-E2 / R6（x/Pow(0.5)）

![图 162：T4-fp32 / A2a / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_162.png)

#### T4-fp32 / A2a / E3

图 163：T4-fp32 / A2a / E3 / R1（Rsqrt 后乘 x）

![图 163：T4-fp32 / A2a / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_163.png)

图 164：T4-fp32 / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 164：T4-fp32 / A2a / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_164.png)

图 165：T4-fp32 / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 165：T4-fp32 / A2a / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_165.png)

图 166：T4-fp32 / A2a / E3 / R4（Pow(-0.5) 后乘 x）

![图 166：T4-fp32 / A2a / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_166.png)

图 167：T4-fp32 / A2a / E3 / R5（x/Sqrt）

![图 167：T4-fp32 / A2a / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_167.png)

图 168：T4-fp32 / A2a / E3 / R6（x/Pow(0.5)）

![图 168：T4-fp32 / A2a / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_168.png)

#### T4-fp32 / A2b / E1-E2

图 169：T4-fp32 / A2b / E1-E2 / R1（Rsqrt 后乘 x）

![图 169：T4-fp32 / A2b / E1-E2 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_169.png)

图 170：T4-fp32 / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）

![图 170：T4-fp32 / A2b / E1-E2 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_170.png)

图 171：T4-fp32 / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）

![图 171：T4-fp32 / A2b / E1-E2 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_171.png)

图 172：T4-fp32 / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）

![图 172：T4-fp32 / A2b / E1-E2 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_172.png)

图 173：T4-fp32 / A2b / E1-E2 / R5（x/Sqrt）

![图 173：T4-fp32 / A2b / E1-E2 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_173.png)

图 174：T4-fp32 / A2b / E1-E2 / R6（x/Pow(0.5)）

![图 174：T4-fp32 / A2b / E1-E2 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_174.png)

#### T4-fp32 / A2b / E3

图 175：T4-fp32 / A2b / E3 / R1（Rsqrt 后乘 x）

![图 175：T4-fp32 / A2b / E3 / R1（Rsqrt 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_175.png)

图 176：T4-fp32 / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）

![图 176：T4-fp32 / A2b / E3 / R2（Sqrt→Reciprocal 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_176.png)

图 177：T4-fp32 / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）

![图 177：T4-fp32 / A2b / E3 / R3（Sqrt→1/RMS 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_177.png)

图 178：T4-fp32 / A2b / E3 / R4（Pow(-0.5) 后乘 x）

![图 178：T4-fp32 / A2b / E3 / R4（Pow(-0.5) 后乘 x）](../../../docs/zh/figures/rms_norm_fusion_pass_178.png)

图 179：T4-fp32 / A2b / E3 / R5（x/Sqrt）

![图 179：T4-fp32 / A2b / E3 / R5（x/Sqrt）](../../../docs/zh/figures/rms_norm_fusion_pass_179.png)

图 180：T4-fp32 / A2b / E3 / R6（x/Pow(0.5)）

![图 180：T4-fp32 / A2b / E3 / R6（x/Pow(0.5)）](../../../docs/zh/figures/rms_norm_fusion_pass_180.png)

### 维度恢复、直接广播与 gamma 适配

以下补图使用 T0/A1/E1-E2/R1 展开完整链，突出新增节点和位置；它们说明其他主图采用同类适配时必须核对的连接方式，不把任意形状或任意恢复链宣称为合法。

图 181：K1：ReduceMean 后单个 Reshape 将 [2] 恢复为 [2,1,1]，再加 epsilon。

![图 181：K1：ReduceMean 后单个 Reshape 将 [2] 恢复为 [2,1,1]，再加 epsilon。](../../../docs/zh/figures/rms_norm_fusion_pass_181.png)

图 182：K1：先完成 epsilon 和 Rsqrt，再用单个 Reshape 将 [2] 恢复为 [2,1,1]。

![图 182：K1：先完成 epsilon 和 Rsqrt，再用单个 Reshape 将 [2] 恢复为 [2,1,1]。](../../../docs/zh/figures/rms_norm_fusion_pass_182.png)

图 183：K1：动态非归约前缀 B 保留，ReduceMean 后两步插入单维，[B]→[B,1]→[B,1,1]。

![图 183：K1：动态非归约前缀 B 保留，ReduceMean 后两步插入单维，[B]→[B,1]→[B,1,1]。](../../../docs/zh/figures/rms_norm_fusion_pass_183.png)

图 184：K1：两步插入单维位于 Rsqrt 后，动态前缀 B 保持不变。

![图 184：K1：两步插入单维位于 Rsqrt 后，动态前缀 B 保持不变。](../../../docs/zh/figures/rms_norm_fusion_pass_184.png)

图 185：K1：第一步恢复在均值后，第二步恢复在 Rsqrt 后，逐节点证明恢复和广播。

![图 185：K1：第一步恢复在均值后，第二步恢复在 Rsqrt 后，逐节点证明恢复和广播。](../../../docs/zh/figures/rms_norm_fusion_pass_185.png)

图 186：K2：x=[1,4,16]、axes=[-2,-1]，不保留归约维得到 [1]，直接广播与 [1,1,1] 等价。

![图 186：K2：x=[1,4,16]、axes=[-2,-1]，不保留归约维得到 [1]，直接广播与 [1,1,1] 等价。](../../../docs/zh/figures/rms_norm_fusion_pass_186.png)

图 187：gamma 适配：x=[2,64]、gamma=[1,64]，替换图先把 gamma Reshape 为 [64]，再输入 RmsNorm。

![图 187：gamma 适配：x=[2,64]、gamma=[1,64]，替换图先把 gamma Reshape 为 [64]，再输入 RmsNorm。](../../../docs/zh/figures/rms_norm_fusion_pass_187.png)

## 使用约束

- x 必须是已知 rank 的 ND 张量，rank 为 1～8；归约轴为非空、无重复的连续尾轴，归约尾维必须为已知正数。多轴归约要求 gamma 与该后缀精确匹配。
- gamma 的 shape 必须静态。右对齐后，非归约前缀必须全为 1，归约尾维与 x 完全一致；必要时 Reshape 为精确归约后缀。不能把一般 batch/sequence 广播或动态 gamma 当作合法形态。gamma 的值可以由运行时输入提供。
- A2a/A2b 需要静态 x，按归约尾维计算 N；只接收与 N 或按常量 dtype 舍入后的 1/N 精确一致的常量，不接受动态计算的 N。
- epsilon 必须是有限、非负、可按 FP32 精确表示的常量或 Adds 属性；不能是运行时输入。Pow 指数及 R3 分子 1 均精确检查，不以近似值放行。
- K1 的 Reshape/Unsqueeze/UnsqueezeV2/ExpandDims 必须逐步证明参数与 shape 一致，仅恢复归约单维，保持非归约前缀。K2 必须证明直接广播与 keep_dims=true 等价；[B,S] 通常不能直接广播到 [B,S,H]。
- 仅 G1 参与融合，归一化后再乘 gamma；不把乘法结合律重排后的 G2/G3 当作同一模式。
- 输出侧 beta（Add/AddV2/Adds，包括经过 Cast 的情形）拒绝。全 shape 残差 Add/AddV2 只有通过广播及精度守卫才留在边界外；带归一化后降精度的候选仍拒绝此类残差。
- 统计中间值不能被图外节点复用，控制边、共享 Cast 和执行流必须满足闭包及边界约束；输出 shape/dtype/format 必须与原图一致。
- 替换图经过 GeUtils::InferShape、输出契约检查和 CheckNodeSupportOnAicore；失败则保留原图。这些结构和支持性检查不能代替精度 2.0 的数值回归。
- 本图册没有增加融合路径或改变代码守卫，也没有新增上板或性能验收结果。T1/T5 拒绝、T2/T4-low 已知精度风险及性能稳定性未完成的状态不因补图而改变。

## 支持的型号

按当前任务的平台范围，仅 A5、MC62（1952）、A6 进入融合检查，使用公共 CheckNpuArch 判断 3510/5102/9201/9202 架构，随后仍检查目标 RmsNorm 的支持性。当前上板证据来自 A5，不能将 MC62/A6 的使能范围写成已完成设备验收。
