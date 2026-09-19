# 候选选择差距的绝对耗时

自动配置耗时使用与最快候选配对的前后对照均值；相同自动配置按零差距记。差距仅相对有限已测集合。

## 按百分比差距排序

|用例|M/K/N|自动配置 µs|已测最快 µs|差距 µs|相对差距|搜索归因|
|---|---|---:|---:|---:|---:|---|
|HOLDOUT_PREFILL_NZ_BIAS_000|256/768/152|5.852|3.828|2.024|52.883%|measured_best_was_scored_but_not_selected|
|HOLDOUT_PREFILL_NZ_NOBIAS_000|256/768/152|5.826|3.837|1.989|51.832%|measured_best_was_scored_but_not_selected|
|HOLDOUT_PREFILL_ND_BIAS_000|256/768/152|4.293|3.819|0.474|12.416%|measured_best_was_scored_but_not_selected|
|HOLDOUT_PREFILL_ND_NOBIAS_000|256/768/152|4.282|3.838|0.444|11.573%|measured_best_was_scored_but_not_selected|
|HOLDOUT_PREFILL_ND_NOBIAS_018|769/22416/4584|275.656|252.144|23.512|9.325%|measured_best_geometry_not_visited|
|HOLDOUT_PREFILL_ND_BIAS_018|769/22416/4584|275.482|254.916|20.566|8.068%|measured_best_geometry_not_visited|
|HOLDOUT_DECODE_NZ_NOBIAS_000|1/768/792|3.876|3.676|0.200|5.443%|measured_best_resource_choice_not_enumerated|
|HOLDOUT_PREFILL_ND_NOBIAS_023|830/14264/16304|575.787|553.704|22.084|3.988%|measured_best_geometry_not_visited|

## 按绝对微秒差距排序

|用例|M/K/N|自动配置 µs|已测最快 µs|差距 µs|相对差距|搜索归因|
|---|---|---:|---:|---:|---:|---|
|HOLDOUT_PREFILL_ND_NOBIAS_018|769/22416/4584|275.656|252.144|23.512|9.325%|measured_best_geometry_not_visited|
|HOLDOUT_PREFILL_ND_NOBIAS_023|830/14264/16304|575.787|553.704|22.084|3.988%|measured_best_geometry_not_visited|
|HOLDOUT_PREFILL_ND_BIAS_023|830/14264/16304|577.466|555.835|21.631|3.892%|measured_best_geometry_not_visited|
|HOLDOUT_PREFILL_ND_BIAS_018|769/22416/4584|275.482|254.916|20.566|8.068%|measured_best_geometry_not_visited|
|HOLDOUT_PREFILL_NZ_BIAS_023|830/14264/16304|472.057|467.325|4.732|1.013%|measured_best_was_scored_but_not_selected|
|HOLDOUT_PREFILL_NZ_BIAS_018|769/22416/4584|209.182|204.473|4.709|2.303%|measured_best_was_scored_but_not_selected|
|HOLDOUT_PREFILL_NZ_NOBIAS_023|830/14264/16304|471.981|467.620|4.361|0.933%|measured_best_was_scored_but_not_selected|
|HOLDOUT_DECODE_ND_BIAS_023|254/16312/15536|186.550|182.389|4.161|2.282%|measured_best_geometry_pruned_by_K64_guard|
