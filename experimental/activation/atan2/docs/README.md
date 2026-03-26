# **需求背景**

## **需求来源**

基于Atan2算子历史TBE版本，使用Ascend C编程语言进行改造与优化，以提升算子在昇腾芯片上的执行效率和泛化能力。

## **TBE源码分析**

通过对Atan2算子TBE版本的源码（`atan2_compute`、`_atan_compute`、`_do_taylor`、`_init_atan2_mask`）进行分析，当前支持的能力与核心逻辑如下：

1. **支持的数据类型**：输入 x1（y分量）、x2（x分量）均支持 float16、float32 两种数据类型，两者须保持一致，输出 y 类型与输入相同。

2. **广播支持**：TBE实现通过 `shape_util.broadcast_shapes` 和 `tbe.broadcast` 支持 x1 与 x2 的形状广播，广播后 shape 一致再进行逐元素计算。

3. **高精度保护**：若输入为 float16，且平台支持 float32 的 `vadd` 操作，则在计算前将 x1、x2 强制转换为 float32，计算完成后再转换回 float16，以防止中间计算精度损失。

4. **核心计算逻辑**，分为三层：

   * **atan(y/x) 计算（`_atan_compute`）**：对 y/x 的绝对值调用 `_do_taylor`，利用 Taylor 展开实现反正切；对 |y/x|>1 的区间，转换为 `|(|y/x|-1)/(|y/x|+1)|` 后再展开并补偿 π/4；最终乘以 sign(y/x) 恢复符号。

   * **Taylor展开（`_do_taylor`）**：
     - 当 $|x| \leq \tan(\pi/8)$ 时：$\text{atan}(x) \approx x - \frac{x^3}{3} + \frac{x^5}{5} - \frac{x^7}{7} + \cdots$（6阶截断）
     - 当 $\tan(\pi/8) < |x| \leq 1$ 时：令 $y = \frac{x - \tan(\pi/8)}{1 + x \cdot \tan(\pi/8)}$，$\text{atan}(x) \approx \text{atan}(y) + \pi/8$（4阶截断）
     - 取两段的 `vmin` 自动选取精度更高的一段。

   * **象限修正（`_init_atan2_mask` 与 `atan2_compute`）**：
     - 构造掩码：`x_lt_zero_y_mask`（当 x<0 时为 sign(y)，否则为 0）、`y_cmp_zero`（sign(y)）。
     - 当 x=0 时（`vcmpsel` / `vsel`），直接令结果为 $\text{sign}(y) \cdot \frac{\pi}{2}$。
     - 当 x≠0 时，对 atan(y/x) 补加象限修正量 $\text{sign}(y) \cdot [x<0] \cdot \pi$（x<0 时对结果加 ±π）。

5. **数学公式**总结：

$$\text{atan2}(y, x) = \begin{cases} \arctan(y/x) & x > 0 \\ \arctan(y/x) + \pi & x < 0,\ y \geq 0 \\ \arctan(y/x) - \pi & x < 0,\ y < 0 \\ +\pi/2 & x = 0,\ y > 0 \\ -\pi/2 & x = 0,\ y < 0 \end{cases}$$

Atan2算子TBE实现整体流程图如下：

```mermaid
flowchart TD
    A([输入 x1 / x2]) --> B["形状广播: broadcast_shapes + broadcast"]
    B --> C{"dtype == float16 且平台支持 float32 vadd?"}
    C -- 是 --> D["cast_to float32"]
    C -- 否 --> F
    D --> F["_init_atan2_mask → x_lt_zero_y_mask, y_cmp_zero"]
    D --> G["vdiv(y, x) → _atan_compute → res"]
    C -- 否 --> G
    F --> I{"x == 0?"}
    G --> I
    I -- 是 --> J["sign(y) × π/2"]
    I -- 否 --> K["保留 atan(y/x) 结果"]
    J --> L["vcmpsel 选择结果"]
    K --> L
    L --> M["象限修正: res += sign(y) × x_lt_zero_y_mask × π"]
    M --> N{"原 dtype == float16?"}
    N -- 是 --> O["cast_to float16"]
    N -- 否 --> P
    O --> P([输出 y])
```

```mermaid
flowchart TD
    A(["_atan_compute(input_x)"]) --> B{"dtype == float16 且平台支持 float32 vadd?"}
    B -- 是 --> C["cast_to float32"]
    B -- 否 --> D
    C --> D["abs_data = vabs(input_x)"]
    D --> E["分支1: _do_taylor(abs_data) → res1"]
    D --> F["分支2: abs_data2 = vabs((abs-1)/(abs+1)), _do_taylor(abs_data2) + π/4 → res2"]
    E --> G["res = vmin(res1, res2)"]
    F --> G
    G --> H["res = res × sign(input_x)"]
    H --> I(["返回 atan(input_x)"])
```

```mermaid
flowchart TD
    A(["_do_taylor(x)"]) --> E["区间1: res2 = Horner(x, TAYLOR) ≈ x - x³/3 + x⁵/5 - ..."]
    A --> C["区间2: y = vabs((x - tan(π/8)) / (1 + x·tan(π/8))), res1 = Horner(y) + π/8"]
    E --> G["vmin(res1, res2) — 自动选精度更高段"]
    C --> G
    G --> F([返回])
```

# **需求分析**

## **外部组件依赖**

不涉及外部组件依赖。

## **内部适配模块**

适配Aclnn接口调用。

## **需求模块设计**

### **算子原型**

| **名称** | **类别** | **dtype** | **format** | **shape** | **介绍** |
|--|--|--|--|--|--|
| x1 | 输入 | fp16/fp32 | ND | all | atan2(y,x) 中的 y 分量（x1 与 x2 的 dtype 须一致） |
| x2 | 输入 | fp16/fp32 | ND | all | atan2(y,x) 中的 x 分量（x1 与 x2 的 dtype 须一致） |
| y | 输出 | fp16/fp32 | ND | 与 x1 相同 | 逐元素计算 atan2(x1, x2) 的结果 |

## **算子支持型号**

Atlas A2 训练系列产品 / Atlas 800I A2推理产品

# **需求详细设计**

## **使能方式**

| **上层框架** | **涉及的框架勾选** |
|--|--|
| TF训练/推理 | |
| Pytorch训练/推理 | |
| ATC推理 | √ |
| Aclnn直调 | √ |
| OPAT调优 | |
| SGAT子图切分 | |

# **需求总体设计**

### **host侧设计方案**

Atan2是逐元素的二元算子，在host侧将两个输入Tensor的所有元素视作一维连续数组进行处理和数据切分，不涉及规约或跨元素依赖。

**任务均分策略**：根据输入Tensor的总元素个数计算总任务量，结合硬件核数（coreNum）进行均分，确保各计算核心均匀分配数据块。

#### **1) 分核策略**

* 以32字节（BLOCK_SIZE）为最小数据粒度，将总输入字节数转换为 `blocksTotal`。
* 优先使用满核原则，`blocksTotal / coreNum` 得到每核基础 block 数（`everyCoreInputBlockNum`）。
* 若不能整除，余出的 block 数即为大核数量 `tailBlockNum`：
  * **大核（big core）**：处理 `bigCoreDataNum = (everyCoreInputBlockNum + 1) × BLOCK_SIZE / sizeof(T)` 个元素。
  * **小核（small core）**：处理 `smallCoreDataNum = everyCoreInputBlockNum × BLOCK_SIZE / sizeof(T)` 个元素。
* 核内再按 `tileDataNum` 进一步切分为多个 tile，tile 数由 `finalBigTileNum` / `finalSmallTileNum` 记录，最后一个 tile 的元素数为 `bigTailDataNum` / `smallTailDataNum`。

#### **2) 数据分块和内存优化策略**

* **UB内存大小获取**：通过 `ascendcPlatform.GetCoreMemSize(UB)` 获取平台 UB 总大小，按如下布局计算单 tile 元素数 `tileDataNum`。

* **UB布局（以 N = tileDataNum 为单位）**：

  | 用途 | 大小（字节） |
  |--|--|
  | VECIN x1（double-buf） | 2 × N × sizeof(T) |
  | VECIN x2（double-buf） | 2 × N × sizeof(T) |
  | VECOUT y（double-buf） | 2 × N × sizeof(T) |
  | float32 scratch × 5（tmp0~tmp4） | 5 × N × sizeof(float) |
  | uint8_t Atan 内部临时空间（atanTmpBuf） | 8 × N × sizeof(float)（保守估算） |

  总计：对于 float32 类型，每元素占约 76 字节（UB_TOTAL_FACTOR = 19 个 float32 槽）。取 worst-case 保守值，计算公式为：

  ```
  tileDataNum = floor((ubSize / sizeof(float)) / UB_TOTAL_FACTOR)
                向下对齐至 8 的倍数（32字节 / sizeof(float)）
  ```

* **双缓冲（Double Buffer）**：VECIN 和 VECOUT 均采用 BUFFER_NUM=2 的双缓冲，实现搬运与计算流水线并行。

* **atanTmpSize**：`AscendC::Atan` 需要一块 uint8_t 类型的 `sharedTmpBuffer`，其大小由 `GetAtanMaxMinTmpSize` 获取（当前保守使用 `8 × tileDataNum × sizeof(float)`），在 Tiling 阶段计算后写入 `Atan2TilingData.atanTmpSize`，Kernel Init 时据此分配 `atanTmpBuf`。

#### **3) tilingkey规划策略**

Atan2 本质是纯粹的逐元素二元运算，行为逻辑唯一，无需划分不同 tilingKey：

* **Key 0**：全量逐元素计算，对所有数据执行 atan2(x1, x2)。

### **kernel侧设计方案**

Kernel侧执行 Init 和 Process 两个阶段，Process 包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1. **初始化阶段（Init）**：读取 TilingData 参数，根据核号（`GetBlockIdx()`）判断当前核为大核或小核，设置对应的 `coreDataNum`、`tileNum`、`tailDataNum`；初始化 GM 地址偏移；按 `tileDataNum` 分配 VECIN/VECOUT Queue 和5块 float32 scratch TBuf（tmp0~tmp4），以及 `atanTmpBuf`。

2. **精度保护机制**：Atan2 内部全程在 float32 精度下运算（对应 TBE 源码逻辑）。若输入类型为 half（float16），则在 Compute 阶段首先将 VECIN 数据 Cast 到 float32；若输入为 float32，则通过 `Adds(..., 0.0f, n)` + `ReinterpretCast<float>()` 复制至 float32 scratch，复用统一的 float32 计算路径。

3. **计算阶段（Compute）**，共 8 步，采用 branch-free SIMD soft-blend 实现，与 TBE 象限修正逻辑等价：

   **Scratch buffer 分配**：

   | scratch | 用途 |
   |--|--|
   | tmp0 | yF → yF/xF → \|yF/xF\| → sign_x_soft → unsigned_out |
   | tmp1 | xF → \|xF\| → blend_xne0 |
   | tmp2 | ind_xlt0 → blend×(base_atan−π/2) |
   | tmp3 | ind 分母过渡 → sign_y |
   | tmp4 | base_atan = Atan(\|yF/xF\|) |
   | atanTmpBuf | Atan 内部 uint8_t 临时空间 |

   ```
   Step 1: 输入转 float32
     若 T==half : Cast(tmp0, yLocal, CAST_NONE, n)
                  Cast(tmp1, xLocal, CAST_NONE, n)
     若 T==float: Adds(tmp0, yLocal.ReinterpretCast<float>(), 0.0f, n)
                  Adds(tmp1, xLocal.ReinterpretCast<float>(), 0.0f, n)
     → tmp0 = yF,  tmp1 = xF

   Step 2: ind_xlt0 = (x<0)?1:0  → tmp2
     Mins(tmp2, tmp1, 0.0f, n)    // tmp2 = min(xF, 0)
     Abs (tmp2, tmp2, n)          // tmp2 = |min(xF,0)|
     Adds(tmp3, tmp2, ε, n)       // tmp3 = |min(xF,0)| + ε  (借用tmp3)
     Div (tmp2, tmp2, tmp3, n)    // tmp2 = ind_xlt0 ∈ [0,1]

   Step 3: sign_y = yF/(|yF|+ε)  → tmp3
     Abs (tmp3, tmp0, n)          // tmp3 = |yF|
     Adds(tmp3, tmp3, ε, n)       // tmp3 = |yF| + ε
     Div (tmp3, tmp0, tmp3, n)    // tmp3 = sign_y ∈ (-1,+1]

   Step 4: base_atan = Atan(|yF/xF|)  → tmp4
     Div(tmp0, tmp0, tmp1, n)     // tmp0 = yF/xF (x=0时为±Inf，Step5 blend消除)
     Abs(tmp0, tmp0, n)           // tmp0 = |yF/xF|
     Atan(tmp4, tmp0, atanTmp, n) // tmp4 = Atan(|yF/xF|) ∈ [0,π/2]  (dst≠src)

   Step 5: blend_xne0 = |xF|/(|xF|+ε)  → tmp1
     Abs (tmp1, tmp1, n)          // tmp1 = |xF|
     Adds(tmp0, tmp1, ε, n)       // tmp0 = |xF| + ε  (借用tmp0)
     Div (tmp1, tmp1, tmp0, n)    // tmp1 = blend_xne0 ≈ 1(x≠0), 0(x=0)

   Step 6: unsigned_out → tmp0
     公式: sign_x_soft × blend × (base_atan − π/2) + π/2
     Muls(tmp0, tmp2, -2.0f, n)       // tmp0 = −2×ind_xlt0
     Adds(tmp0, tmp0,  1.0f, n)       // tmp0 = sign_x_soft ∈ {+1,−1}
     Adds(tmp2, tmp4, -π/2,  n)       // tmp2 = base_atan − π/2
     Mul (tmp2, tmp1,  tmp2, n)       // tmp2 = blend×(base_atan−π/2)
     Mul (tmp0, tmp0,  tmp2, n)       // tmp0 = sign_x_soft×blend×(base_atan−π/2)
     Adds(tmp0, tmp0,  π/2,  n)       // tmp0 = unsigned_out

   Step 7: out = sign_y × unsigned_out  → tmp0
     Mul(tmp0, tmp3, tmp0, n)

   Step 8: float32 结果转回 T  → outLocal
     若 T==half : Cast(outLocal, tmp0, CAST_NONE, n)
     若 T==float: Adds(outLocal.ReinterpretCast<float>(), tmp0, 0.0f, n)
   ```

4. **象限正确性验证（对应 TBE 逻辑）**：

   | 条件 | TBE 公式 | Ascend C soft-blend | 结果 |
   |--|--|--|--|
   | x>0 (ind=0, blend≈1) | atan(y/x) | +1×1×(base−π/2)+π/2 = base | ∈[0,π/2]，乘 sign_y ✓ |
   | x<0 (ind=1, blend≈1) | atan(y/x)+sign(y)×π | −1×1×(base−π/2)+π/2 = π−base | 乘 sign_y ✓ |
   | x=0 (blend=0) | sign(y)×π/2 | 0+π/2 = π/2 | 乘 sign_y ✓ |

5. **输出阶段**：将 outLocal EnQue 到 VECOUT 队列，CopyOut 阶段通过 DataCopy 写回 GM。

Kernel侧整体流程图如下：

```mermaid
flowchart TD
    A([atan2 kernel 入口]) --> B

    subgraph Init["Init()"]
        B{"GetBlockIdx < tailBlockNum?"}
        B -- 大核 --> C["coreDataNum=bigCoreDataNum, tileNum=finalBigTileNum"]
        B -- 小核 --> D["coreDataNum=smallCoreDataNum, tileNum=finalSmallTileNum"]
        C --> E["SetGlobalBuffer: x1 / x2 / y + 偏移"]
        D --> E
        E --> F["InitBuffer: VECIN×2, VECOUT, tmp0~4(float32), atanTmpBuf(uint8)"]
    end

    F --> G

    subgraph Process["Process()"]
        G["for i=0..tileNum-1: processDataNum = 末tile ? tailDataNum : tileDataNum"]
        G --> H["CopyIn: DataCopy GM → VECIN (x1, x2)"]
        H --> I["Compute(i)"]
        I --> J["CopyOut: DataCopy VECOUT → GM"]
        J --> G
    end

    subgraph Compute["Compute(i)"]
        I --> S1{"T == half?"}
        S1 -- 是 --> S1A["Cast: half → float32  (tmp0=yF, tmp1=xF)"]
        S1 -- 否 --> S1B["ReinterpretCast + Adds: float → float32 scratch  (tmp0=yF, tmp1=xF)"]
        S1A --> S2["Step2: ind_xlt0=(x<0)?1:0 → tmp2  [Mins→Abs→Adds→Div]"]
        S1B --> S2
        S2 --> S3["Step3: sign_y=yF/(|yF|+ε) → tmp3  [Abs→Adds→Div]"]
        S3 --> S4["Step4: base_atan=Atan(|yF/xF|) → tmp4  [Div→Abs→Atan]"]
        S4 --> S5["Step5: blend_xne0=|xF|/(|xF|+ε) → tmp1  [Abs→Adds→Div]"]
        S5 --> S6["Step6: unsigned_out = sign_x_soft × blend × (base-π/2) + π/2 → tmp0"]
        S6 --> S7["Step7: out = sign_y × unsigned_out → tmp0"]
        S7 --> S8{"T == half?"}
        S8 -- 是 --> S8A["Cast: float32 → half → outLocal"]
        S8 -- 否 --> S8B["ReinterpretCast + Adds: float32 → float → outLocal"]
    end

    S8A --> K([输出 y])
    S8B --> K
```

## **支持硬件**

| **支持的芯片版本** | **涉及勾选** |
|--|--|
| 香橙派OrangePi AIpro | |
| Atlas 200I/500 A2推理产品 | |
| Atlas 800I/T A2 | √ |

## **算子约束限制**

* 当前Ascend C版本不支持广播（x1 与 x2 必须具有相同 shape），这与 TBE 版本支持广播存在差异。
* x1 与 x2 的 dtype 须保持一致（float16 或 float32）。
* 不支持 bfloat16（TBE 版本同样不支持 bfloat16）。

# **特性交叉分析可维可测分析**

## **精度标准/性能标准**

| **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
|--|--|--|
| 精度标准 | 不低于TBE版本 | 历史TBE对标 |
| 性能标准 | 不低于TBE版本 | 历史TBE对标 |

## **兼容性分析**

新算子Ascend C化，不涉及对外接口的不兼容性分析。

## **关联的Issue**

暂无

## **测试**

不涉及

## **文档更新**

无

## **类型标签**

* [ ] Bug修复
* [ ] 新特性
* [ ] 性能优化
* [ ] 文档更新
* [x] 其他，请描述：社区任务算子设计文档
