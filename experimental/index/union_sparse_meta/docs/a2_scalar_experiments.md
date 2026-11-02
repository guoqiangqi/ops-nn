# A2 scalar table experiment, 2026-11-02

Base: 6457722a1. The opt-in TABLE_FAST/UNROLL controls hoist row/window state and UB pointers; public behavior is unchanged. TABLE_FAST defaults to0 pending complete dispatch acceptance.

All unroll1/2/4 candidates passed384 complete-output precision cases. Real Y8/W8/K512,513 (warmup5/repeat50/3 groups, forward/reverse): original ~7.6/7.7ms; unroll1 ~6.50/6.64ms; unroll2 ~6.43/6.56ms; unroll4 ~6.22/6.29ms.

Unroll4 full309-spec windows found136 stable gains and12 stable regressions (~9¨C11%, large logical-KV/W16/32 cases). Unconditional unroll4 is rejected. This commit records the independently tested experiment; it does not enable that candidate globally.

Source archives, installed kernel/tiling SHA256, all JSON and logs:
`/home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102/results/s1_fast{1,2,4}/` and `s1_fast4_acceptance_comparison.json`.

Only complete three-int32-output checks including padding count as precision evidence. Runtime vendor identity is asserted. No PR update/push.
