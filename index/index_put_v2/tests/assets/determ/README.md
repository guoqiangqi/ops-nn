# IndexPutV2 确定性模板 ST 资产（ttk 插件）

本目录是 IndexPutV2 确定性全局排序模板的 ttk 测试插件，配套两个 ST 用例 CSV：

- `tests/st/arch35/ttk_aclnn_index_put_impl_determ_st.csv`：ACLNN 通路（`ttk aclnn`），227 例
- `tests/st/arch35/ttk_kernel_index_put_v2_determ_st.csv`：Kernel 通路（`ttk kernel`），224 例

## 来源

用例来自 Ascend950PR_958b 上已完成执行的 `aclnnIndexPutImpl` ttk campaign 结果文件：
131 例通过（普通通路精度比对），96 例为重复替换场景在非确定性执行下与 FIRST 基准不匹配的记录。
`golden.py` 按用户提供的参考实现移植（FIRST 替换基准 + FP32 拓宽累加基准），并通过
`manifest.json` + `customize_inputs` 按 `pattern`（same/hotspot/negative/alternating/runs/reverse/unique）
物化确定性输入数据，保证用例可复现。

## 运行

```bash
python3 -m ttk aclnn -i index/index_put_v2/tests/st/arch35/ttk_aclnn_index_put_impl_determ_st.csv \
    --plugin-path index/index_put_v2/tests/assets/determ
python3 -m ttk kernel -i index/index_put_v2/tests/st/arch35/ttk_kernel_index_put_v2_determ_st.csv \
    --plugin-path index/index_put_v2/tests/assets/determ
```

## 用例语义

- ACLNN CSV：131 例原样启用；96 例重复替换场景标注 `attributes.batch_deterministic_level=1`，
  由 ttk 注入确定性执行后验证 FIRST 路径（本 PR 的新模板，或其他平台的确定性链路）。
- Kernel CSV：仅保留 op def 支持的 8 种 dtype（int16 仅存在于 ACLNN，已剔除）。
  重复替换与窄浮点（FP16/BF16）重复累加需要确定性执行才能与基准一致，这些用例同样标注
  `batch_deterministic_level=1`；由于 ttk kernel 模式当前不注入确定性（仅 aclnn/e2e 注入），
  它们暂以 `is_enabled=False` 保留，待 runner 支持后启用。其余 61 例
  （无重复替换、整型累加按位回绕、FP32 累加容差比对）默认启用。
