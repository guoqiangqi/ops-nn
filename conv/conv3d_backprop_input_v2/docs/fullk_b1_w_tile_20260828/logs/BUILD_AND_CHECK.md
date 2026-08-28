# 构建与检查摘要

## 环境

- 设备：Ascend950DT_9592，device 0，V120
- CANN：`/home/linruihan/Ascend/cann-9.2.0`
- 分支：`split-win`

## 结果

| 项目 | 结果 |
|---|---|
| ophost 构建 | `2026-08-28 17:06–17:15 UTC`，`bash build.sh --ophost -j8` PASS |
| high-performance kernel | 40/40 PASS |
| 可选 HF32 抽查/补编 | 0–5、39 PASS；5 在移走失效 stale lock 后串行 PASS |
| 4 例冒烟 | 4/4 冻结精度、OOB PASS |
| 48 例正式测试 | 48/48 有效，无 `not run` |
| strict sync | 1 file / 0 findings |
| 安装态恢复 | 与测试前备份哈希一致 |

HF32 其余变体不是 BF16 NCDHW FullK 分支的验收门禁，因此未保留大体积、重复且噪声较多的
全量构建日志。正式性能命令与原始 TTK 输出保留在 `../full48/`。

首次执行在清理历史构建缓存时发现
`build/binary/ascend950/bin/ascend950/conv3d_transpose_v2` 缺少属主读权限；只修复该精确缓存目录的
属主权限后原命令重跑成功。该事件发生在编译前，不属于源码编译失败。
