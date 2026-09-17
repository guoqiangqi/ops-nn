# opencode 报错 "postinstall script was not run" 解决方案

## 报错现象

```
Error: opencode-ai's postinstall script was not run.
```

## 原因

`opencode-ai` 是 npm 包，真正的二进制靠 `postinstall` 脚本安装。该错误说明安装时脚本没被执行，常见三种情况：

1. 安装时加了 `--ignore-scripts`，或 npm 配置里 `ignore-scripts=true`
2. 用了 pnpm（默认不运行 postinstall）
3. 环境被重建/切换（容器重建、nvm 切换 node 版本等），新环境里的包是复制过来的，脚本没跑过

## 修复方法（按顺序试）

### 方法1：手动运行 postinstall（最快）

```bash
cd $(npm root -g)/opencode-ai && node postinstall.mjs
```

### 方法2：重装并确保不跳过脚本

```bash
npm config get ignore-scripts          # 如果返回 true，先执行下一行
npm config set ignore-scripts false
npm reinstall -g opencode-ai
```

## 根治（避免重复踩坑）

```bash
# 关闭 ignore-scripts
npm config set ignore-scripts false

# 如果是 pnpm 安装的，改用 npm 重装，或允许其构建脚本
pnpm approve-builds
```

## 方法1跑了仍报错：平台二进制包缺失

该错误实际是 `bin/opencode` 启动脚本找不到**平台专属二进制包**（如 `opencode-linux-x64`）时报的。postinstall 跑了但没装上，说明平台包（optionalDependencies）没被安装。

### 诊断

```bash
# 1. 看平台包是否存在、二进制是否在
ls $(npm root -g)/opencode-ai/node_modules/
ls $(npm root -g)/opencode-ai/node_modules/opencode-linux-x64/bin/ 2>/dev/null

# 2. 确认是否忽略了 optional 依赖
npm config get omit
npm config get optional
```

大概率是第 2 步 `omit` 里含 `optional`，或 lockfile 从别的平台复制过来，导致平台包被跳过。

### 修复

```bash
# 若 omit 包含 optional，去掉
npm config delete omit

# 彻底重装
npm uninstall -g opencode-ai
npm cache verify
npm i -g opencode-ai --include=optional
```

仍不行则手动补装平台包：

```bash
cd $(npm root -g)/opencode-ai
npm i opencode-linux-x64    # 按平台选择，见下
node postinstall.mjs
```

平台包名对照（`uname -m` 查看架构）：

| 平台 | 包名 |
| --- | --- |
| Linux x86_64 (glibc) | `opencode-linux-x64` |
| Linux aarch64 | `opencode-linux-arm64` |
| Alpine (musl) x86_64 | `opencode-linux-x64-musl` |
| Alpine (musl) aarch64 | `opencode-linux-arm64-musl` |
| macOS / Windows | `opencode-darwin-*` / `opencode-windows-*` |

## 平台包和二进制都在但仍报错：PATH 里可能有多个 opencode

诊断：

```bash
which -a opencode
ls -l $(npm root -g)/opencode-ai/node_modules/opencode-linux-x64/bin/opencode
head -40 $(npm root -g)/opencode-ai/bin/opencode
```

两种常见情况：

1. **`which -a` 显示多个**：如还有 `~/.opencode/bin/opencode`（官方 install 脚本装的），它排在 PATH 前面，优先执行的是坏的那个。删掉多余的或调整 PATH 顺序。

2. **二进制无执行权限**：第 2 条命令看权限位，没有 `x` 则：

   ```bash
   chmod +x $(npm root -g)/opencode-ai/node_modules/opencode-linux-x64/bin/opencode
   ```

绕过 launcher 直接验证二进制本身：

```bash
$(npm root -g)/opencode-ai/node_modules/opencode-linux-x64/bin/opencode --version
```

- 能输出版本号 → 问题在 PATH 指向的启动脚本
- 跑不了 → 二进制损坏，重装平台包

## 实例：PATH 里是 /usr/local/bin/opencode 而非 npm-global 那份

现象：

- `which -a opencode` 只有 `/usr/local/bin/opencode`（另一个独立安装，报错的是它）
- npm-global 下的平台二进制存在且有执行权限
- npm 包内 `bin/opencode` 启动脚本缺失（安装不完整，但不影响直接用二进制）

### 方法A（推荐）：直接用已修好的 npm-global 那份

```bash
# 1. 确认二进制好使
/data/x00944070/xjh/.npm-global/lib/node_modules/opencode-ai/node_modules/opencode-linux-x64/bin/opencode --version

# 2. 让 PATH 优先用 npm-global 的（写进 ~/.bashrc 永久生效）
export PATH="$HOME/.npm-global/bin:$PATH"
```

若 `~/.npm-global/bin/opencode` 软链不存在：

```bash
npm i -g opencode-ai --force   # 重建 bin 软链
# 或手动建链
ln -sf "$(npm root -g)/opencode-ai/node_modules/opencode-linux-x64/bin/opencode" ~/.npm-global/bin/opencode
```

优点：不需要 sudo，绕开 /usr/local 下损坏的安装。

## 注意事项

- 使用 nvm 时，全局包装在对应 node 版本目录下（`~/.nvm/versions/node/<版本>/lib/node_modules`），切换 node 版本后需重新执行 `npm i -g opencode-ai`
- 容器/镜像重建后环境丢失属正常现象，把 `npm i -g opencode-ai` 加进环境初始化脚本可一劳永逸
