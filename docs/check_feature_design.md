# OpsNN install.sh `--check` 功能设计文档

## 1. 概述

`--check` 是 OpsNN run 包安装脚本 `install.sh` 的一个独立操作类型参数，用于**检查当前 OpsNN 包与其他已安装 CANN 组件（atc、fwkacllib、compiler、fwkplugin 等）之间的版本兼容性**。

`--check` 与 `--full` / `--upgrade` / `--uninstall` 四者互斥，属于"只检查、不安装"的独立操作模式。

---

## 2. 使用方式

```bash
# 模式一：自动发现（推荐）
./cann-xxx-ops-nn_xxx.run --check

# 帮助信息
./cann-xxx-ops-nn_xxx.run --help
```

---

## 3. 整体架构与流程

```
┌─────────────────────────────────────────────────────────────┐
│                    install.sh --check                        │
├─────────────────────────────────────────────────────────────┤
│  1. 参数解析 (get_opts)                                      │
│     ├── 识别 --check，设置 IS_CHECK=y                       │
│     └── CONFLICT_CMD_NUMS 计数确保四选一互斥                │
│                                                              │
│  2. 互斥校验 (check_opts)                                    │
│     └── 只允许一个操作类型（full/upgrade/uninstall/check）   │
│                                                              │
│  3. --check 分支 (main)                                      │
│     └── 若 IS_CHECK=y，调用 do_version_check()              │
│         └── 自动发现模式                                    │
│             ├── PATH 含 ccec_compiler → path_version_check  │
│             └── PATH 不含 ccec_compiler → find_version_check│
│                                                              │
│  4. 版本兼容性判定                                           │
│     ├── 获取 ops_nn 自身 version.info                       │
│     ├── 获取目标组件 version.info                           │
│     └── 调用 check_pkg_ver_deps() 判定兼容性                │
│                                                              │
│  5. 结果输出                                                 │
│     └── show_relation() 打印 SUCC / WARNING                 │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. 核心代码解析

### 4.1 参数解析与互斥控制

在 `install.sh` 的 `get_opts()` 中，`--check` 被解析为一个独立的操作类型，与 `--full`/`--upgrade`/`--uninstall` 一样会递增 `CONFLICT_CMD_NUMS`：

```bash
while true; do
  case "$1" in
    --full)
      IS_INSTALL="y"
      CONFLICT_CMD_NUMS=$(expr $CONFLICT_CMD_NUMS + 1)
      shift
      ;;
    --upgrade)
      IS_UPGRADE="y"
      CONFLICT_CMD_NUMS=$(expr $CONFLICT_CMD_NUMS + 1)
      shift
      ;;
    --uninstall)
      IS_UNINSTALL="y"
      CONFLICT_CMD_NUMS=$(expr $CONFLICT_CMD_NUMS + 1)
      shift
      ;;
    --check)
      IS_CHECK="y"
      CONFLICT_CMD_NUMS=$(expr $CONFLICT_CMD_NUMS + 1)
      shift
      ;;
    ...
  esac
done
```

`check_opts()` 确保四选一：

```bash
check_opts() {
  if [ "${CONFLICT_CMD_NUMS}" != 1 ]; then
    echo "[OpsNN] [ERROR]: only support one type: full/upgrade/uninstall/check"
    exit 1
  fi
}
```

---

### 4.2 主入口分支（main 函数）

`--check` 在 `main()` 中位于 `check_opts()` 之后、`init_env()` 之前，目的是**跳过所有安装/卸载的环境初始化逻辑**：

```bash
main() {
  get_run_path "$@"
  startlog
  get_opts "$@"
  check_opts

  # --check 分支：直接执行版本检查，不进入安装流程
  if [ "${IS_CHECK}" = "y" ]; then
    do_version_check
    exitlog
    exit 0
  fi

  init_env           # 以下逻辑被 --check 跳过
  check_pre_install
  mkdir_install_path
  install_package
  uninstall_package
  pre_check_only
}
```

---

### 4.3 模式分发器：do_version_check()

`do_version_check()` 是 `--check` 的入口函数，执行自动发现模式：

```bash
do_version_check() {
  local path_env_list_val=$(env | grep -w PATH)
  local path_ccec_compile_val=$(echo ${path_env_list_val} | grep -w "ccec_compiler")
  if [ "${path_ccec_compile_val}" != "" ]; then
    path_version_check "${path_env_list_val}"
  else
    find_version_check
  fi
}
```

---

### 4.4 PATH 环境变量检查（path_version_check）

当用户环境 PATH 中包含 `ccec_compiler` 时，直接遍历 PATH 中的相关路径进行版本检查，**无需全盘搜索**，性能最优：

```bash
path_version_check() {
  local path_env_list="$1"
  check_opp_version_file                     # 获取 ops_nn 自身版本
  local ret_check_opp_version_file=$opp_ver_info

  local path_list=$(echo "${path_env_list}" | cut -d"=" -f2)
  local array=$(echo ${path_list} | awk '{split($0,arr,":");for(i in arr) print arr[i]}')

  for var in ${array}; do
    local path_ccec_compile=$(echo ${var} | grep -w "ccec_compiler")
    if [ "${path_ccec_compile}" != "" ]; then
      # ccec_compiler 的父目录即组件根目录（如 atc/、compiler/）
      local pkg_path_val=$(dirname $(dirname "${path_ccec_compile}"))
      local last_component=$(select_last_dir_component "${pkg_path_val}")
      local ret_pkg_name=$last_component

      local version_file=$(check_version_file "${pkg_path_val}" "${ret_pkg_name}")
      local ret_check_relation=$(check_relation "${ret_check_opp_version_file}" \
                                   "${ret_pkg_name}" "${version_file}")
      show_relation "${ret_check_relation}" "${ret_pkg_name}" "${pkg_path_val}"
    fi
  done
}
```

---

### 4.5 兜底：文件系统搜索（find_version_check）

当 PATH 中不存在 `ccec_compiler` 时，退而使用 `find` 在文件系统中搜索。搜索范围因用户权限而异：

- **root 用户**：搜索 `/usr/local`
- **普通用户**：搜索 `${HOME}`

```bash
find_version_check() {
  local ccec_compiler_path=""
  if [ "$(id -u)" != "0" ]; then
    local atc_res=$(find ${HOME} -name "ccec_compiler" 2>/dev/null | grep Ascend | grep atc)
    local fwk_res=$(find ${HOME} -name "ccec_compiler" 2>/dev/null | grep Ascend | grep fwk)
    local comp_res=$(find ${HOME} -name "ccec_compiler" 2>/dev/null | grep Ascend | grep Ascend/compiler)
    ccec_compiler_path="$atc_res $fwk_res $comp_res"
  else
    local atc_res=$(find /usr/local -name "ccec_compiler" 2>/dev/null | grep Ascend | grep atc)
    local fwk_res=$(find /usr/local -name "ccec_compiler" 2>/dev/null | grep Ascend | grep fwk)
    local comp_res=$(find /usr/local -name "ccec_compiler" 2>/dev/null | grep Ascend | grep Ascend/compiler)
    ccec_compiler_path="$atc_res $fwk_res $comp_res"
  fi

  check_opp_version_file
  local ret_check_opp_version_file=$opp_ver_info

  for var in ${ccec_compiler_path}; do
    if [ -z "${var}" ]; then
      continue
    fi
    local run_pkg_path_val=$(dirname "${var}")
    local last_component=$(select_last_dir_component "${run_pkg_path_val}")
    local version_file=$(check_version_file "${run_pkg_path_val}" "${last_component}")
    local ret_check_relation=$(check_relation "${ret_check_opp_version_file}" \
                                 "${last_component}" "${version_file}")
    show_relation "${ret_check_relation}" "${last_component}" "${run_pkg_path_val}"
  done
}
```

---

### 4.6 公共基础函数

#### select_last_dir_component —— 组件名识别

从路径的最后一个目录名识别 CANN 组件类型，支持 atc、fwkacllib、compiler、fwkplugin：

```bash
select_last_dir_component() {
  local path="$1"
  local last_component=$(basename "${path}")
  if [ "${last_component}" = "atc" ]; then
    last_component="atc"
  elif [ "${last_component}" = "fwkacllib" ]; then
    last_component="fwkacllib"
  elif [ "${last_component}" = "compiler" ]; then
    last_component="compiler"
  elif [ "${last_component}" = "fwkplugin" ]; then
    last_component="fwkplugin"
  fi
  echo "${last_component}"
}
```

#### check_opp_version_file —— 获取 ops_nn 版本

按优先级查找 ops_nn 自身的 `version.info`：

```bash
check_opp_version_file() {
  # 优先级1：run 包内（相对 install.sh 所在目录）
  if [ -f "${CURR_PATH}/../version.info" ]; then
    opp_ver_info="${CURR_PATH}/../version.info"
  # 优先级2：已安装到系统的标准路径
  elif [ -f "${DEFAULT_INSTALL_PATH}/${OPP_PLATFORM_DIR}/share/info/version.info" ]; then
    opp_ver_info="${DEFAULT_INSTALL_PATH}/${OPP_PLATFORM_DIR}/share/info/version.info"
  # 优先级3：已安装到系统的旧版路径
  elif [ -f "${DEFAULT_INSTALL_PATH}/${OPP_PLATFORM_DIR}/version.info" ]; then
    opp_ver_info="${DEFAULT_INSTALL_PATH}/${OPP_PLATFORM_DIR}/version.info"
  else
    logandprint "[ERROR]: ERR_NO:${FILE_NOT_EXIST}; The [${OPP_PLATFORM_DIR}] version.info not exists."
    exit 1
  fi
}
```

> **注意**：run 包解压后的目录结构中，`install.sh` 位于 `share/info/ops_nn/script/`，`version.info` 位于 `share/info/ops_nn/`，因此使用 `../version.info`。

#### check_relation —— 兼容性判定核心

依赖打包时注入的 `common_func.inc`，调用其中的 `check_pkg_ver_deps` 函数：

```bash
check_relation() {
  local opp_ver_info="$1"
  local req_pkg_name="$2"
  local req_pkg_version="$3"
  if [ -f "${COMMON_INC_FILE}" ]; then
    . "${COMMON_INC_FILE}"
    check_pkg_ver_deps "${opp_ver_info}" "${req_pkg_name}" "${req_pkg_version}"
    local ret_situation=$ver_check_status
    echo "${ret_situation}"   # SUCC / FAIL
  else
    logandprint "[ERROR]: ERR_NO:${FILE_NOT_EXIST}; The ${COMMON_INC_FILE} not exists."
    echo "FAIL"
  fi
}
```

`check_pkg_ver_deps` 的实现位于 `common_func.inc`，其逻辑为：
- 读取 `version.info` 中的版本号
- 对照 `version_compatiable.inc` 中声明的依赖关系
- 返回 `ver_check_status`（`SUCC` 或 `FAIL`）

---

## 5. 模式说明

| 特性 | 自动发现模式 |
|------|-------------|
| 触发方式 | `--check` |
| 核心逻辑 | `find_version_check` / `path_version_check` |
| 路径来源 | 自动从 PATH 或文件系统发现 |
| 交互行为 | 失败直接输出 WARNING（不中断） |
| 适用场景 | 快速检查系统已安装的所有 CANN 组件 |
| 性能 | PATH 模式下极快；find 模式较慢 |

---

## 6. 文件修改清单

| 文件 | 修改内容 |
|------|----------|
| `scripts/package/ops_nn/scripts/install.sh` | 新增 `--check` 参数解析、`do_version_check` 入口、7 个版本检查辅助函数、main() 中的检查分支 |
| `scripts/package/ops_nn/scripts/help.info` | 新增 `--check` 使用说明 |
| `scripts/package/ops_nn/scripts/ver_check.sh` | 修正 `check_opp_version_file` 的 `version.info` 查找路径（`../version.info`），新增 `share/info/version.info` 查找 |

---

## 7. 关键依赖说明

`--check` 功能在运行时依赖以下公共脚本，这些文件由打包流程（CPack / package.py）自动复制到 run 包的 `share/info/ops_nn/script/` 目录下：

- `common_func.inc` —— 提供 `check_pkg_ver_deps` 版本兼容性判定函数
- `version_compatiable.inc` —— 提供版本兼容性配置数据
- `common_func_v2.inc` —— 公共工具函数库
- `version_cfg.inc` —— 版本配置信息

如果上述文件缺失，`check_relation()` 会降级返回 `FAIL` 并输出错误日志。
