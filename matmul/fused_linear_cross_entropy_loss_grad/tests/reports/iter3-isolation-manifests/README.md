# 迭代三 Wave2 A2/3 隔离回归清单归档

4 轮构建（同一工作目录 `/home/m00813309/gitcode/ops-nn-a5`，命令/清理策略完全一致）的
flceg kernel 产物 md5 清单：

- `cur_910b.md5` / `cur_910_93.md5`：当前分支 HEAD `868c41e17`（含全部 A5 修改）
- `base_910b.md5` / `base_910_93.md5`：master 基线 `e03c2c959`（A5 修改全部退场）
- `verdict.txt`：逐 soc 对账输出（43 项/轮 × 2 soc 全一致，diff 为空）

清单三组内容：kernel 二进制（8×`.o`+8×meta `.json`）、编译参数 manifest（`gen/`）、
构建输入 binary.json 拷贝（`tbe/config/`）。方案与判读见 `../iter3-isolation-report.md`。
