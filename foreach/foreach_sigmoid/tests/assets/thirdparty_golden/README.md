# ForeachSigmoid 第三方 Golden（ST 参照）

- 来源：operator-artifacts `cannbot-simt/ForeachSigmoid/deliverables/thirdparty_golden/`（仓 @ `9863085`，2026-10-20 static-st-review 使用的交付件字节）。
- 用途：ST/TTK `--plugin` 第三方参考（`__spec__` 注册 kernel/aclnn 通路）。
- 区分：`../golden.py` 为本仓 fix 分支新增的 UT Golden（torch 计算，双通路注册），与本目录交付件版本内容不同，各自保留。
- `golden_origin.py` 为交付件原始版本，供与研究参考版分开核对。

入库说明：本目录副本按 ops-nn 合规要求替换为完整 CANN Open Software License 头并经 ruff format，与交付件原件字节不同、代码语义一致；逐字节原件见 operator-artifacts 交付目录（仓 @ `9863085`）及 Longtail-fix `group_06/<算子>/golden/thirdparty_golden/` 副本。
