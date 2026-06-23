# upsample_linear1d 设计审查修复响应（第1轮）- MDE

## 修复概要
- 审查报告: /home/zhongheng/code/gen_simt_code/logs/upsample_linear1d/reviews/04_upsample_linear1d_design_review_v1.md
- 修复文档: /home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/02_upsample_linear1d_mde.md
- 修复时间: 2026-06-08 23:00:00
- 修复范围: 仅修复 MDE 问题 #3（infershape 缺少 scales>0 重算逻辑）

## 问题逐项响应

| # | 审查问题 | 是否接受 | 修复措施 | 根因追溯 | 修改前 | 修改后 |
|---|---------|---------|---------|---------|--------|--------|
| 3 | MDE infershape仅直接使用outputSize ATTR值推导输出shape，缺少scales>0时重新计算outputSize=floor(L*scales)的逻辑分支 | 接受 | 在 infershape 代码中补充 scales>0 时的 outputSize 重算分支：获取 REG_OP ATTR scale（Float，index=2），当 scale>0 时 outLen=floor(L*scale)（double精度乘法后截断），当 scale<=0 时保持使用 outputSize ATTR 值；在 _infershape.cpp 设计章节增加关键说明表格和注意事项 | op_mde_skill 未对 infershape 的 scales 分支做显式约束；SE 文档决策#5/#11明确指出"scales>0时Host侧计算outputSize=floor(L*scales)"但 MDE 设计时遗漏了此逻辑 | infershape 仅获取 outputSize ATTR 并直接设置 yShape[2]=outLen，无 scales 分支 | infershape 获取 scales ATTR（Float index=2），scales>0 时 outLen=floor(L*scales)（double精度计算），scales<=0 时保持 outputSize ATTR 值，outLen<=0 校验增强含 inputLength/scales 诊断信息 |

## 具体修改内容

### 修改1: _infershape.cpp 设计章节（第7.2节）

**修改位置**: 7.2 代码文件规划 → _infershape.cpp 设计

**修改内容**:
1. 在章节标题下新增"⚠️ scales>0 时 outputSize 重算逻辑说明"段落，引用 SE 文档决策#5/#11
2. 在 infershape 代码中：
   - 新增获取 scales 属性（`GetAttrs()->GetFloat(2)`）
   - 新增 `scales > 0.0f` 分支：`outLen = static_cast<int64_t>(floor(static_cast<double>(inputLength) * static_cast<double>(scales)))`
   - `scales <= 0` 时保持使用 outputSize ATTR 值（无额外代码）
   - 增强 `outLen <= 0` 校验：错误信息包含 inputLength 和 scales 诊断值
   - 注释更新：`yShape->SetDim(2, outLen)` 注释标注"scales>0时为重算值，scales<=0时为ATTR值"
3. 新增"infershape 中 scales>0 重算逻辑的关键说明"表格（场景/来源/公式/对齐依据）
4. 新增"⚠️ 注意"段落：说明 REG_OP ATTR scale 为 Float（32bit），aclnn scales 为 double（64bit），infershape 使用 double 精度计算以减少截断误差

### 修改2: 切分策略设计（第2.1节）

**修改位置**: 核数计算公式中 totalElements 注释

**修改内容**: `totalElements = N * C * outputSize` → `totalElements = N * C * outputLength  // outputLength为infershape推导后的值（scales>0时=floor(L*scales)，scales<=0时=outputSize[0]）`

### 修改3: Tiling参数说明表（第3.1节）

**修改位置**: totalNum 参数说明

**修改内容**: `N * C * outputSize` → `N * C * outputLength（outputLength 为 infershape 推导后的值）`

## 修复验证

### 文档完整性检查: 通过

关键章节结构完整性确认：
- [x] 第1章 设计概述（含精度风险与规避） - 未修改，完整
- [x] 第2章 切分策略设计 - 已修改 totalElements 注释，完整
- [x] 第3章 Tiling数据结构设计 - 已修改 totalNum 说明，完整
- [x] 第4章 数据搬入搬出设计 - 未修改，完整
- [x] 第5章 计算逻辑设计 - 未修改，完整
- [x] 第6章 线程排布设计 - 未修改，完整
- [x] 第7章 代码文件规划 - 已修改 _infershape.cpp 设计，完整
- [x] 第8章 性能预估 - 未修改，完整
- [x] 第9章 风险与注意事项 - 未修改，完整
- [x] 第10章 设计确认 - 未修改，完整

### 修复后 infershape 逻辑与 SE 文档一致性验证

| SE 文档规格点 | MDE infershape 实现 | 一致性 |
|--------------|--------------------|--------|
| SE 1.2: scales<=0时使用outputSize | scales<=0时outLen=outputSize[0] | ✅ 一致 |
| SE 1.2: scales>0时outputSize=floor(L*scales) | scales>0时outLen=floor(L*scales) | ✅ 一致 |
| SE 5.4: y.shape=[N,C,outputSize[0]] | yShape=[N,C,outLen] | ✅ 一致 |
| SE 5.5: y.dtype=x.dtype | _def.cpp DataType配置未修改，y.dtype=x.dtype | ✅ 一致 |
| SE 决策#5: scales>0时rwidth=1.0/scales | rwidth计算在Tiling函数中，不受infershape修改影响 | ✅ 一致 |
| SE 决策#11: scales>0时Host侧计算outputSize=floor(L*scales) | infershape中scales>0时计算outLen=floor(L*scales) | ✅ 一致 |