# Tiling 变量含义表

> 算子：l2_normalize
> 数据来源：tiling 源码变量提取

| tiling_var | semantic_name | category | type | desc | shape_contribution |
|------------|--------------|----------|------|------|--------------------|
| `axisList.empty()` | axis_list_empty | input_variable | bool | axis 属性经负轴折叠、越界校验、排序去重后的规约轴列表是否为空（l2_normalize_tiling.cpp:798）；empty()==true 即无规约轴（axis 为空/缺省 {}），路由 ELEWISE 逐元素路径。 | - |
| `es` | x_dtype_element_size | input_variable | int64 | x dtype 的单元素字节数 = dtypeBits/8（l2_normalize_tiling.cpp:764），fp16=2 / fp32=4（dtype 编码见 C5）；参与全部 UB 预算不等式，决定 full-load/split-D 与 ARA/MULTI_SEG 的 chunk 边界。 | - |
| `info.a0Size` | a_dims_product_right_of_first_r | input_variable | uint64 | 首个 R 段右侧（更内侧）全部 A 维尺寸的连乘积（l2_normalize_tiling.cpp:244）；==1 表示 R 段位于最内层（尾轴形态 AR），>1 表示 R 段内侧仍有 A 维（ARA 形态）。 | shape_relation=info.a0Size = product of kept (non-reduced) dims to the right of the first reduced segment in x.shape |
| `info.a1Size` | a_dims_product_left_of_first_r | input_variable | uint64 | 首个 R 段左侧（更外层）全部 A 维尺寸的连乘积（l2_normalize_tiling.cpp:241-243），即 AR/ARA 布局的行数/组数；==1 且 dimNum>0 且 isReduce[0] 时序列 R 前导（MULTI_SEG 前插 A[1]，:608）。 | shape_relation=info.a1Size = product of kept (non-reduced) dims to the left of the first reduced segment in x.shape |
| `info.innerA0Size` | a_dims_product_right_of_last_r | input_variable | uint64 | 最后一个 R 段右侧（最内层）A 维尺寸连乘积（l2_normalize_tiling.cpp:244-246）；==1 ⟺ 折叠序列以 R 结尾（MULTI_SEG AR 内层块形态），>1 ⟺ 以 A 结尾（ARA 内层 tile 形态，同 key 参数变体）。 | shape_relation=info.innerA0Size = product of kept (non-reduced) dims to the right of the last reduced segment in x.shape |
| `info.rSize` | first_r_segment_length | input_variable | uint64 | 折叠后首个 R（规约）段的长度（l2_normalize_tiling.cpp:227-229）；AR 族按 CeilAlign(rSize,128) 参与full-load/split-D 判定，ARA 族参与 rChunkMax 求解。 | shape_relation=info.rSize = length of the first contiguous reduced-dim run (product of merged reduced dims) in x.shape |
| `info.segCount` | collapsed_r_segment_count | input_variable | uint32 | 维度折叠（去 size-1 A 维、相邻同类型合并）后 R（规约）连续段的数量（CollapseDims, l2_normalize_tiling.cpp:218-237）；==1 且 a0Size==1 走 AR 族，==1 且 a0Size>1 走 ARA，>=2 走 MULTI_SEG。 | shape_relation=info.segCount = number of maximal contiguous reduced-dim runs in the collapsed x.shape marked by axis |
| `info.totalNum` | x_total_numel | input_variable | uint64 | x 所有维度尺寸的连乘积（元素总数）；任一 dim 为 0 时等于 0，路由到 EMPTY 空张量回退（l2_normalize_tiling.cpp:794）。 | shape_relation=info.totalNum = numel(x) = product(x.shape[i]) over all rank dims; representative=rank-1..8 任意 shape；含 0 维（如 [0]、[2,0,3]）时值为 0 |
| `ubFactorN` | ar_fullload_max_resident_rows | internal_variable | int64 | AR full-load 布局单核可驻留的最大行数，内部派生量：ubFactorN = SolveArFullLoadRows(CeilAlign(info.rSize, AR_ROW_ALIGN_2VL=128), es, ubBudget)（l2_normalize_tiling.cpp:805），其中 es=x dtype 字节数（fp16=2/fp32=4，:764）、ubBudget=ubSize-8KB（:770）；返回 0 表示按 2VL 对齐后单行也无法驻留 UB，边界值反推（rSize 阈值）由 Task D 完成。 | - |
