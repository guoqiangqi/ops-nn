### gitcode_opsnn_stats.py 使用说明

本文档简单说明 `gitcode_opsnn_stats.py` 脚本的功能、调用方式和主要参数，用于对 `cann/ops-nn` 仓进行开发者与算子统计。

---

### 一、脚本功能概述

- **D1 开发者数**  
  在给定日期前（含）在 GitCode 社区有“留痕”的开发者数量，留痕包括：
  - Issue 的创建者
  - PR 的创建者
  - Issue 评论者
  - PR 评论者  
  以上按用户去重统计。

- **D2 开发者数**  
  在给定日期前（含）其 PR 已被合入（merged）的开发者数量，统计口径为：
  - `merged_at <= 截止日` 的 PR 作者（按作者去重）。

- **回收算子数**  
  - 仅统计 `experimental/` 目录下，由已合入 PR 引入或修改的算子数；
  - 算子 ID 的定义可配置（按一级目录 `top_dir`，或按文件名 `file_stem` 去后缀）；
  - 分别给出截止日 1 / 截止日 2 的累计算子数。

- **可选：邮箱筛选（如包含 `huawei`）**  
  在 D1/D2 去重用户集合基础上，根据不同邮箱来源（GitCode 主页 / PR 提交 / 本地 git log）统计：
  - 截止日 1：邮箱包含指定子串的 D1 / D2 / (D1∪D2) 人数  
  - 截止日 2：同上

---

### 二、基本调用方式

建议先配置 GitCode Token：

```powershell
set GITCODE_TOKEN=你的GitCodeToken
```

#### 1. 全量统计（不含邮箱过滤）

```powershell
python gitcode_opsnn_stats.py
```

默认行为：
- 仓库：`owner=cann`，`repo=ops-nn`
- 截止日期 1：`2025-12-30`
- 截止日期 2：脚本运行当日
- 算子目录：`experimental/`
- 算子 ID：`top_dir`（即 `experimental/<top_dir>/...` 的一级目录数）

输出示例：

```text
=== 统计结果 ===
截止1: 2025-12-30  D1=<...>  D2=<...>  回收算子数=<...>
截止2: 2026-03-26  D1=<...>  D2=<...>  回收算子数=<...>
(debug) 检测到 merged PR 数量=<...>，merged PR 作者去重=<...>
```

#### 2. 带邮箱筛选（推荐本地 git 模式）

利用本地 `ops-nn` 仓的 `git log` 中的 `author.name/author.email` 做匹配，不依赖用户主页是否填写邮箱：

```powershell
python gitcode_opsnn_stats.py ^
  --email-filter huawei ^
  --email-method local_git ^
  --local-repo-path ops-nn ^
  --local-git-max-commits 0
```

说明：
- `--email-filter huawei`：不区分大小写匹配 email 中是否包含 `huawei`；
  - 支持多个关键词任意命中（OR），用逗号分隔，例如：`--email-filter huawei,partner,silicon`
- `--email-method local_git`：
  - 跑本地 `git log --all --format=%aN|%aE` 建立 `author.name -> author.email` 映射；
  - 用 GitCode 的 `login` 与 `author.name` 做不区分大小写的精确匹配（`login.lower() == name.lower()`）；
  - 命中后检查所有 email 是否有包含 `huawei` 的；
- `--local-repo-path ops-nn`：指定本地 `ops-nn` 仓路径（该目录下需存在 `.git`）；
- `--local-git-max-commits`：限制扫描的最大提交数（`0` 表示全部，提交很多时可以设小一点加速）。

输出会追加一段：

```text
=== Email 筛选结果 ===
email 子串：huawei  email-method=local_git
截止1：D1=<...>  D2=<...>  (D1∪D2)=<...>
截止2：D1=<...>  D2=<...>  (D1∪D2)=<...>
说明：local_git method 使用 git author.name 精确匹配 GitCode login（不区分大小写），再检查 author.email 是否包含筛选子串。
```

#### 3. 快速调试（只看少量 PR）

```powershell
python gitcode_opsnn_stats.py --max-prs-debug 10
```

含义：
- 仍然会拉全量 issue / issue 评论；
- 但在“逐 PR”处理（PR 评论 / D2 / 回收算子统计）阶段，仅处理前 10 条 PR；
- 适合快速验证逻辑是否正确（如 D2 是否开始大于 0、邮箱筛选是否命中等）。

可与邮箱筛选结合使用：

```powershell
python gitcode_opsnn_stats.py ^
  --max-prs-debug 10 ^
  --email-filter huawei ^
  --email-method local_git ^
  --local-repo-path ops-nn ^
  --local-git-max-commits 20000
```

---

### 三、核心统计口径说明

- **D1**：  
  - Issue/PR 创建者（`created_at <= 截止日`），按登录名去重；  
  - 全仓 Issue 评论者＋逐 PR 评论者（`created_at/comment_created_at <= 截止日`），按登录名去重；  
  - 截止日 1 的 D1 是“历史累计”；截止日 2 的 D1 是“到当前的累计”。

- **D2**：  
  - 基于 PR 的 `merged_at` 字段或 PR 详情中的合入时间；  
  - `merged_at <= 截止日 1` 的 PR 作者计入 D2 截止1 和 截止2；  
  - `截1 < merged_at <= 截2` 的 PR 作者只计入 D2 截止2。

- **回收算子数**：  
  - 只看 `merged` 且 `merged_at <= 截止日` 的 PR；  
  - 通过 `GET /pulls/{number}/files` 拿到改动文件列表；  
  - 路径前缀为 `experimental/` 的文件才参与统计，通过 `operator-mode` 映射为算子 ID：  
    - `top_dir`：`experimental/<top_dir>/...`  
    - `file_stem`：取文件名去掉扩展名  
  - 截止1/2 分别给出对应累计去重的算子 ID 数量。

- **邮箱筛选（local_git 模式）**：  
  - 从本地 `ops-nn` 仓 `git log` 中扫描 `author.name/author.email`；  
  - 将 GitCode `login.lower()` 与 `author.name.lower()` 精确匹配；  
  - 对匹配到的作者，如果任一 `author.email` 中包含 `email-filter` 指定的子串，则视为命中；  
  - 分别对 D1、D2 以及 (D1∪D2) 统计命中人数（截止1/截止2）。

---

### 四、常用参数速查

- 仓库与时间：
  - `--owner` / `--repo`：默认 `cann/ops-nn`
  - `--cutoff1`：默认 `2025-12-30`
  - `--cutoff2`：默认=当天
- 算子统计：
  - `--experimental-dir`：默认 `experimental`
  - `--operator-mode`：`top_dir`（默认）或 `file_stem`
- 性能/调试：
  - `--max-pages`：分页最大页数（默认 `200`）
  - `--max-prs-debug`：仅处理前 N 条 PR（默认 `0` 不限制）
  - `--cache-dir` / `--no-cache`：API 调用缓存控制
- 邮箱：
  - `--email-filter`：如 `huawei`（为空则不做邮箱统计）
  - `--email-method`：`profile` / `commit` / `local_git`（推荐 `local_git`）
  - `--local-repo-path`：本地 `ops-nn` 仓路径
  - `--local-git-max-commits`：限制扫描的最大提交数

### 五、测试命令
python3 gitcode_opsnn_stats.py --token gitcode令牌 --email-method local_git --local-repo-path  ops-nn仓绝对路径 --email-filter huawei,partner,silicon

2026/3/27排查数据：
```
=== 统计结果 ===
截止1: 2025-12-30  D1=300  D2=123  回收算子数=13
截止2: 2026-03-27  D1=719  D2=363  回收算子数=13
(debug) 检测到 merged PR 数量=2044，merged PR 作者去重=363

=== Email 筛选结果 ===
email 关键词（任意命中）：huawei, partner, silicon  email-method=local_git
截止1：D1=134  D2=106  (D1∪D2)=134
截止2：D1=323  D2=322  (D1∪D2)=323
说明：local_git method 使用 git author.name 精确匹配 GitCode login（不区分大小写），再检查 author.email 是否包含筛选子串。

注释：
- D1 口径：issue/PR 创建者 + issue/PR 评论作者（created_at <= 截止日）去重。
- D2 口径：merge 接口返回 merged=true 且 merged_at <= 截止日 的 PR 作者去重。
- 回收算子数口径：统计 merged PR 中涉及 `experimental/` 的文件，按 operator-mode=`top_dir` 归并去重。
```