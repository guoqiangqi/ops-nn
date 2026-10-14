# WQBMMV2 ASW 四个 PR 回移植（backport）执行计划 —— 跨仓库版

> 目标：将本仓库（ops-nn，master）上已合入的 4 个 PR 移植到**另一个仓库**的老分支。
> 占位符：`<target-repo>` = 目标仓库本地路径；`<old-branch>` = 目标仓库中的老分支名。

## 0. 先判定：两个仓库是否共享 git 历史

在目标仓库执行：

```bash
cd <target-repo>
git cat-file -t 9f762d03f 2>/dev/null   # 输出 commit = 共享历史；报错 = 不共享
```

- **共享历史**（例如同一份代码的 fork/镜像，commit 对象存在）→ 走 **方案 A**，最干净。
- **不共享历史**（完全是另一个仓库对象库）→ 走 **方案 B**（format-patch + git am）。

无论哪个方案，都不要按"最终态拷文件"的方式移植：11173 删除并重写了 9143 引入的整套 asw_cmct 路径，必须按顺序逐 PR 落地。

### 四个 PR ↔ 提交映射（顺序即执行顺序）

| 顺序 | PR | 提交 | 主题 | 性质 |
|---|---|---|---|---|
| 1 | !9143 | `9f762d03f` | 新增aswcmct模板 | 新增代码（+2091/-26） |
| 2 | !10956 | `7c01bbf00` | A16W8 Fixpipe antiquant scale 缓冲与 l1BufferNum 同级 | 修改（+70/-30，净效果后被 11173 覆盖） |
| 3 | !11173 | `0e9150227` | 伪量化ASW模板性能优化 | 大改（+1307/-2485），删除 9143 老路径 |
| 4 | !11404 | `ac7473f48` | 修复ASW tiling/kernel codecheck检视意见 | 小修（+18/-15） |

---

## 方案 A：共享历史（远程 fetch + cherry-pick）

```bash
cd <target-repo>
git remote add ops-nn-src /mnt/workspace/ops/ops-nn   # 用本地路径即可，也可用 URL
git fetch ops-nn-src master

git checkout <old-branch>
git checkout -b backport/wqbmmv2-asw
git tag backup/before-asw-backport

git cherry-pick -x 9f762d03f   # !9143
git cherry-pick -x 7c01bbf00   # !10956
git cherry-pick -x 0e9150227   # !11173
git cherry-pick -x ac7473f48   # !11404
```

冲突处理见第 3 节。验证与收尾见第 4、5 节。

---

## 方案 B：不共享历史（format-patch + git am）

### B.1 生成补丁（在本仓库 /mnt/workspace/ops/ops-nn 执行）

```bash
cd /mnt/workspace/ops/ops-nn
mkdir -p /tmp/asw_patches && rm -f /tmp/asw_patches/*.patch

git format-patch -1 9f762d03f --stdout > /tmp/asw_patches/01-pr9143-aswcmct.patch
git format-patch -1 7c01bbf00 --stdout > /tmp/asw_patches/02-pr10956-a16w8-scale.patch
git format-patch -1 0e9150227 --stdout > /tmp/asw_patches/03-pr11173-asw-perf.patch
git format-patch -1 ac7473f48 --stdout > /tmp/asw_patches/04-pr11404-codecheck.patch

ls -la /tmp/asw_patches/
```

文件名带序号前缀，`/tmp/asw_patches/*.patch` 的 glob 顺序即为应用顺序，不要改名破坏排序。

### B.2 检查并对齐 ASW 基座（关键前置步骤）

ASW 基础文件来自本仓库的根提交 `c4da6a105`（初始代码导入，无父提交），老分支里可能**没有或版本不同**。以 `9f762d03f^`（即 `7d9fe1d20`，PR 9143 落地前的树）为基座快照，先比对目标分支：

```bash
# 在本仓库导出基座快照
mkdir -p /tmp/asw_base
git archive 9f762d03f^ \
  matmul/weight_quant_batch_matmul_v2 \
  matmul/common/cmct \
  | tar -x -C /tmp/asw_base

# 与目标仓库老分支比对（目标仓库执行）
cd <target-repo>
git checkout <old-branch>
diff -rq /tmp/asw_base/matmul/weight_quant_batch_matmul_v2 matmul/weight_quant_batch_matmul_v2 | head -50
diff -rq /tmp/asw_base/matmul/common/cmct matmul/common/cmct | head -50
```

判定：

- 关键基座文件全部存在且 diff 很小 → 直接进 B.3。关键文件指：
  - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp/.h`
  - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`
  - `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h`
  - `op_kernel/arch35/weight_quant_batch_matmul_v2_kernel_util.h`
  - `tests/ut/op_host/test_weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`
- 基座文件缺失 → 先从快照拷入并单独提交：
  ```bash
  cd <target-repo>
  git checkout -b backport/wqbmmv2-asw
  cp -r /tmp/asw_base/matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.* matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/
  cp -r /tmp/asw_base/matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h \
        /tmp/asw_base/matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h \
        matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/
  git add -A && git commit -m "backport: wqbmmv2 ASW 基座文件（对齐 ops-nn 7d9fe1d20）"
  ```
  注意：`matmul/common/cmct` 公共库目标分支若差异大，**不要整体拷贝**，只在对 B.3 打补丁冲突时按需补齐符号。

### B.3 按序应用补丁（目标仓库执行）

```bash
cd <target-repo>
git checkout <old-branch>
git checkout -b backport/wqbmmv2-asw        # 若 B.2 已建分支则跳过
git tag backup/before-asw-backport

git am -3 /tmp/asw_patches/*.patch
```

`git am` 成功则 4 个提交按序落地，作者/提交信息保留。

**`git am` 在某一枪失败时**（老分支上下文不同，很常见）：

```bash
git am --abort                                   # 放弃本次 am 会话
# 已成功的补丁保持已提交状态，从失败的那枪开始改用 reject 方式：
git apply --reject /tmp/asw_patches/0X-*.patch   # X = 失败那枪的序号
# 修复所有 .rej 文件（对照补丁内容手工合入），确认无遗漏后：
find . -name '*.rej' -delete
git add -A
git commit -m "<该 PR 的原始提交信息，从 patch 文件 Subject 行拷贝>"
# 继续下一枪，直到 4 个补丁全部落完
```

也可用 `patch -p1 --dry-run < 0X.patch` 先预演冲突面。

---

## 3. 冲突处理要点（两个方案通用）

1. **cmct 公共库**（`block_scheduler_policy.h` / `dispatch_policy.h` / `device_utils.h`）：9143 加、11173 删，净零。冲突时以"第 3 枪落完后与基座一致"为校验目标；若老分支 cmct 差异太大，可在这两个文件的 hunk 上直接跳过（记下手动核实项）。
2. **modify/delete 冲突**（第 3 枪删除 asw_cmct 五个文件时）：本组文件除 9143/10956 外无人改动，直接 `git rm`。
3. **不要提前手工删除 asw_cmct 文件**，让第 3 枪自己删，否则必冲突。
4. 每落一枪立即编译（见第 4 节），不要攒到最后。

## 4. 验证（目标仓库执行）

```bash
# 1) 编译（按目标仓库标准流程）
bash build.sh --pkg

# 2) UT：wqbmmv2 host 侧
#    tests/ut/op_host/test_weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp
#    tests/ut/op_host/test_weight_quant_batch_matmul_v2_iterbatch_tiling.cpp

# 3) 与本仓库 master 终态比对（14 个净改动文件应基本一致）：
cd /mnt/workspace/ops/ops-nn
for f in \
  matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp \
  matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h \
  matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp \
  matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.h \
  matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp \
  matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2.cpp \
  matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h \
  matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h \
  matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h \
  matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h \
  matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_kernel_util.h \
  matmul/weight_quant_batch_matmul_v2/tests/ut/op_host/test_weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp \
  matmul/weight_quant_batch_matmul_v2/tests/ut/op_host/test_weight_quant_batch_matmul_v2_iterbatch_tiling.cpp \
; do diff -u "$f" "<target-repo>/$f" || echo "DIFF: $f"; done
```

通过标准：编译通过；UT 全绿；上述 diff 为空或仅剩老分支自身上下文差异。

## 5. 回滚（目标仓库执行）

```bash
git checkout <old-branch>
git branch -D backport/wqbmmv2-asw          # 工作分支作废
# 若直接在老分支上操作且未 push：
git reset --hard backup/before-asw-backport
```

## 6. 风险与注意事项

1. **平台兼容性（最高优先核实）**：11173 起 tiling 侧新增 `GetCoreMemSize(CoreMemType::L2, ...)`，kernel 走 `__NPU_ARCH__ == 5102`（Ascend 950 / 1952）路径，并用 `unitflag` 硬件隐式同步。老分支的 ascendc 平台头文件/编译宏若不支持，编译或运行会挂——先在老分支 grep 确认 `L2`、`unitflag`、`__FIXED_POINT_ONLY_CUBE_TO_L0C__` 等符号存在。
2. **cmct 公共库版本漂移**：老分支 cmct 与 master 差异大时，9143/11173 的公共文件 hunk 大概率冲突；按第 3 节第 1 条处理。
3. **LFS**：本组 PR 不涉及 LFS 文件；但 ASW 基座快照若含图片等 LFS 内容（本次拷贝仅限 .cpp/.h，无此问题）。
4. **`git am -3` 的局限**：不共享对象库时 `-3` 的 blob 级三方合并不可用，仅靠上下文匹配合并；上下文差异大就走 `git apply --reject` 手工流程（B.3 已覆盖）。
5. **推送**：完成验证后 `git push origin <old-branch>`；老分支若有他人并行开发，先 rebase 远端再推。
