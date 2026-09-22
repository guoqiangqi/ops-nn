# Torch 通路验证 — N/A（结构性不适用）

本算子 GruBlockCell 为 **GEIR-only 交付**（见 TestSpec golden.py 通路声明：
"ACLNN → 不交付（无 aclnnGruBlockCell 接口与 TestSpec）"），Torch 通路不成立的
两项依据：

1. **无 aclnn API**：vendor 包（custom_nn）不含 libcust_opapi.so（env_check.sh
   实测 FAIL 项）——torch 适配层经 aclnn 调用自定义算子，无 aclnn 即无通路载体。
2. **无数学等价的 torch 内置 API**：torch.nn.functional.gru_cell 为 reset_after
   语义 + 拆分权重（w_ih/w_hh 分立），与本算子 reset_before 全融合（wRu 合并
   列序 r|u、wC 候选）数学不等价（golden.py 通路分析原文）。

GEIR 通路验证结果：PASS（logs/geir_build_run.log，2026-09-21 02:12）。
