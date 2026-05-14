---
name: reduce-design-pitfalls
description: Reduce 设计 + VF 实现迭代中犯过的典型错误及正确解法
type: lessons-log
---

# Reduce 设计误题集

记录 `reduce-normal-pattern-design.md` 与相关 VF 实现在多轮迭代中犯过的错及修复。每条结构：**错 → 因 → 正 → 出处**。

---

## 一、命名 / 表述

### 1. ARAR 简写让人对不上轴号
- **错**：UB pattern 写成 `ARAR / ARARAR / ARARARARA`，正文又出现 `A1.i / R2.o` 之类下标
- **因**：读者无法从 `ARAR` 反推 A1 是第一个还是第二个 A，文档自相矛盾
- **正**：UB pattern 一律用 **显式编号**：`A0R0A1R1 / A0R0A1R1A2R2 / A0R0A1R1A2R2A3R3A4`，axis 身份与下标严格一一对应
- **出处**：design §2.1、§7、§8

### 2. tail A 时 CopyOut padding 被忽略
- **错**：§8.2 只描述 "tail A 时 output 连续按 elements 直写"
- **因**：UB 内最内 A 维度仍按 block 对齐；GM 端若最内 A 对应**多根 A 轴**且最内层 size 非 block 倍数，**UB 行尾仍有 padding**，按 elements 直写会把 padding 当数据写出
- **正**：CopyOut 走 `DataCopyPad`，按 `blockLen` 字节精确丢尾 padding；§8 拆成 8.2.1（输出 stride）+ 8.2.2（UB 输出 padding 处理）
- **出处**：design §8.2.2、[[DataCopyPad_detail]]

---

## 二、Regbase VF 编程规范

### 3. 忘记 `__VEC_SCOPE__` 规范
- **错**：VF 内直接写 `if/else`、`static_cast`、循环变量用 `int32_t`、直接读类成员
- **因**：违反 [[ascendc-regbase-vf-programming]] VF 函数约束（不允许运行时 if/else、循环变量必须 `uint16_t`、禁直接访问类成员）
- **正**：标量、判断、类型转换、所有分支决策 → **全部在 `__VEC_SCOPE__` 外**预算；VF 内只剩 `uint16_t` for 循环 + Reg API；运行时分支用 `if constexpr` 替代
- **出处**：`ascendc-regbase-vf-programming.md` "VF 函数约束"

### 4. 用 `Reg::DataCopy` 而非 `LoadAlign / StoreAlign`
- **错**：`AscendC::Reg::DataCopy(reg, ubPtr+off)`
- **因**：新代码 API 选型已切走，`Reg::DataCopy` 不建议使用
- **正**：地址 32B 对齐用 `Reg::LoadAlign / Reg::StoreAlign`；非对齐用 `Reg::LoadUnAlign / Reg::StoreUnAlign` + `UnalignRegFor[Load|Store]` 状态对象配对
- **出处**：`ascendc-regbase-vf-programming.md` "Load/Store"

---

## 三、ClearPadVf 算法

### 5. mask 三段边界没算清，会清掉 valid 数据
- **错**：以 "从最后一个对齐点开始全部清零" 为目标写 mask，把 `[lastBlockStart, validR)` 也写 0
- **因**：UB 行内最内 R 尾部有效数据 `[lastBlockStart, validR)` 落在 last block 前段，**它不是 padding**，清掉就破坏 ReduceSum 结果
- **正**：mask 必须三段精确：
  - `[0, partialStartInBlock)` → mask=0，**保留 valid 尾段**
  - `[partialStartInBlock, padEnd)` → mask=1，**写 0**
  - `[padEnd, VL)` → mask=0，**不写过界**
  - 构造：`padMask = mask(padEnd) AND NOT mask(partialStartInBlock)`
- **出处**：design §11.1.3

### 6. b16 cast→fp32 后 padding 跨多个 fp32 block 未考虑
- **错**：用 "padding 一定在最后一个 block 内" 的假设写实现，单类型模板 `<T=float>` 只传 `rowStride / validLen`
- **因**：CopyIn 按 **InputT 的 block size** 补齐（b16 BS=16），cast 到 fp32 元素数守恒但 fp32 BS=8。例：b16 + R=7 → padding `[7, 16)` 在 fp32 视图下跨 block 0 lane 7 + 整个 block 1
- **正**：函数签名必须**双类型**：
  ```cpp
  template <typename InputT, typename TmpT = float>
  ClearPadVf(__ubuf__ TmpT* base, uint32_t rowCnt, uint32_t validR);
  ```
  `BS_INPUT = 32/sizeof(InputT)` 推 `rowStride`，`BS_TMP = 32/sizeof(TmpT)` 推 mask 块边界
- **出处**：design §11.1.2、§11.1.3

### 7. 跨块 padding 拆成 partial+full 循环是多余的
- **错**：`[partial block]` + `[若干 full block]` 分两段写，外层 row 循环里再套 block 循环
- **因**：一次 `StoreAlign` 写 VL=64 fp32 lane，padding 最大长度 `(BS_INPUT-1) + (BS_TMP-1) = 22 lane`，远 ≪ VL，**一个 store 完全覆盖**
- **正**：单 VL 视窗 + 单 mask 一次盖住所有 padding：
  - 视窗起点 = `partialBlockIdx * BS_TMP`（block 对齐，满足 StoreAlign 要求）
  - mask = `mask(padEnd) AND NOT mask(partialStartInBlock)`
  - `partialStartInBlock = 0`（aligned 边界）自动退化为 `mask(padEnd) AND all = mask(padEnd)`，无需特殊分支
- **出处**：design §11.1.3

---

## 四、Tiling 算法（CPU 模拟验证发现）

### 8. `FloorAlign rUbFactor` 在 R 全载 + R<blockSize 时归零
- **错**：`if (isTailR && rSplit == LastR): rUbFactor = FloorAlign(rUbFactor, blockSize/sizeof(D_T))` 无条件套用
- **因**：当 `rUbFactor == axisShape[rSplit]`（全载、单一 chunk）且整根 R 不足一个 block（如 fp16 + R=8：FloorAlign(8, 16)=0），rUbFactor 被打成 0，tiling 静默失败或后续逻辑产生错误的 chunk 数
- **正**：FloorAlign 只在**真在切多 chunk** 时需要，加守卫：
  ```
  if (isTailR && rSplit == LastR && rUbFactor < axisShape[rSplit]):
      rUbFactor = FloorAlign(rUbFactor, blockSize/sizeof(D_T));
      if (rUbFactor == 0) return TILING_FAIL;  // 走 group 模板
  ```
- **出处**：design §5.2c

### 9. `innerAProd` / `innerRProd` 字段有两种语义不能混用
- **错**：把 §5.1.2 / §5.2 累乘出来的 `innerAProd` / `innerRProd`（含 burst 尾轴 CeilAlign）直接当 "数据元素数" 用在 CopyIn `blockLen` / ReduceSum `srcShape` / ClearPadVf `rowCnt` 等位置
- **因**：这两个字段在文档里同时承担两种角色——"UB 占用预算（对齐后）"和"数据形状（未对齐）"。典型差异：fp32 + 最内 A axisShape=6 时 padded=8、actual=6，混用会让 CopyOut blockLen 多写 2 个元素，或 ReduceSum 的 A 维入参错位
- **正**：实现时显式分两个变量——`innerAProd_padded`（buffer size / UB row stride）与 `innerAProd_actual`（数据语义）。设计文档已在 §5.4 加 ⚠ 注；kernel 实现也要遵循
- **出处**：design §5.4 末尾注

---

## 通用教训

1. **VF 编程前先回查 [[ascendc-regbase-vf-programming]]**：约束容易忘（uint16_t / 无 if-else / 无类成员 / 无数组 / 最多 4 层循环）
2. **写 mask 前先在纸上列三段边界**（保留 / 写 / 不动），每段单独标注后再合并构造，不要直接套"清最后一个 block"等模糊目标
3. **跨类型转换场景下，函数签名必须同时携带"原始类型"和"操作类型"**，不要让调用方手动换算行宽传进来——容易漏算 cast 后的 block 边界变化
4. **决定用 mask 还是循环时，先估算单次 VL 的 lane 数**：fp32 一次 64 lane，多数边界清零场景一个 store 解决；循环只在跨多 VL 时才必要
5. **CopyIn / CopyOut / tmpBuf 处理三者配对检查**：改 CopyIn padding 行为时，立即查 CopyOut 是否对称丢弃 padding、ReduceSum 之前 tmpBuf 清零是否仍正确（pre-elewise 会破坏 CopyIn 时的 0）
6. **简写记号必须能反推**：UB pattern 用 `A0R0A1R1...` 这种编号形式，避免 `ARAR` 类无法与下标对应的歧义记号
7. **对齐参数加守卫**：所有 `FloorAlign` / `CeilAlign` 调用前问一遍"这里是不是已经全载、不需要对齐了？"，避免对齐操作把有效值打成 0
8. **同名字段承担两种语义是坑源**：发现某个变量在 "buffer 预算" 和 "数据形状" 两处都被引用时，立刻拆成两个变量，不要相信"反正都是 N 就行"
