# RED-5 修复过程中的填充区清零 32B 对齐违例缺陷（已闭环）

- **关联检视条目**：RED-5（禁止使用未初始化的变量）修复过程引入的次生缺陷——已在本迭代内发现并闭环
- **状态**：已修复 + NPU 验证通过（PyTorch ST 560/560）
- **日期**：2026-11-21

## 缺陷描述

RED-5 首版修复采用检视报告建议的"拷入后对每行 [cols,pitch) 填充段 Duplicate 清零"方案：

```cpp
for (uint32_t i = 0; i < rows; i++) {
    Duplicate(uF32[i * pitch + cols], 0.0f, pitch - cols);
}
```

该写法在 **cols 非 16 对齐**时触发向量指令起始地址违例：Duplicate 目的起始元素偏移为
`i*pitch + cols`（fp32 字节偏移 `(i*pitch + cols)*4`），cols 非 8 的倍数时该地址**不满足
向量指令 32B 对齐要求**（例：V=129 → cols=129、pitch=144 → 行内偏移 516B，516 % 32 = 4），
AIV 执行向量指令地址违例 → device error type 3、error code 507015。

## 复现证据

- PyTorch ST 首轮复跑（修复包 v1）：`aclnnFusedLinearCrossEntropyLossGrad_L0_002`
  （V=129, bfloat16, highPerf，CSV L0 行）为首例失败——device error 507015；其后同分片
  69 例连续失败（进程/流被错误状态污染），560 用例失败 70（其余 490 全过）。
- 该 70 例在修复前归档基线（st_torch_result_archive_20261121_135158.json）中全部 PASS，
  确认为修复引入的回归。
- 既有 54 条锚定 ST 与 UT 均未覆盖 cols 非 16 对齐（colTail ∈ {128,1024,...} 均对齐，
  pitch==cols 时清零块被跳过），故首轮验证未拦截。

## 修复方案（终版）

改用检视报告 RED-5 的根上路径——**填充区彻底不被读取**，放弃初始化填充区：

1. `ProcessTile`/`ProcessMemSaveTile` 的 Cast 由整 tile `rows*pitch` 全宽改为**逐行
   `count=cols`**（行起始 `i*pitch` 字节偏移恒为 32B 对齐：fp32 行 576B/行、fp16 行 288B/行；
   向量 API count 任意值合法），Mul 计数已为 cols——填充区 [cols,pitch) 自此无任何读取方；
2. 删除填充区清零块（不再需要）；
3. CopyOut 的 blockLen=cols/srcStride 跳填充段布局不变（填充区本就不外送到 GM）。

## 验证

- 新增 CPU 仿真 UT 用例 `vector_stage_v129_col_tail_golden`（V=129：cols=129、pitch=144，
  含尾列 128 的 one-hot 定位写）：OK（2.1s），op_kernel UT 14/14 PASS；
- ST Real 54/54 PASS（新包重装后复跑）；
- PyTorch ST 560/560 全 PASS（含 L0_002 复现用例）——无回归。

## 经验沉淀

1. 向量 API（Duplicate/Mul/Cast 等）的**起始地址必须 32B 对齐**，count 可为任意值——
   对"从行内任意列偏移启动"的向量化操作必须先做对齐核算；
2. 修复"读取未初始化区"类问题优先选择**消除读取**（count 收敛到有效段），而非**补写初始化**
   ——后者引入新的地址对齐约束面；
3. 检视报告建议的修改建议需经过 API 约束核对（本例中建议的"Duplicate 清零"方案未预置对齐约束，
   实现层必须自行核算）。
