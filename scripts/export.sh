#!/bin/bash
# Claude 会话导出脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 默认值
DEFAULT_SESSION_ID=""
DEFAULT_SETTING_DIR="$(pwd)"
DEFAULT_MEMORY_DIR="$(pwd)"
DEFAULT_PROJECT_DIR="$(pwd)"

# 命令行参数
SHOW_HELP=false
EXPORT_SETTING=false
EXPORT_MEMORY=false
EXPORT_PROJECT=false
SESSION_ID=""

# 解析参数
while [[$# -gt 0]]; do
  case "$1" in
    --setting)
      EXPORT_SETTING=true
      shift
      ;;
    --memory)
      EXPORT_MEMORY=true
      shift
      ;;
    --project)
      EXPORT_PROJECT=true
      shift
      ;;
    --skill)
      # 预留接口
      shift
      ;;
    --help)
      SHOW_HELP=true
      shift
      ;;
    --session-id)
      SESSION_ID="$2"
      shift 2
      ;;
    *)
      echo "未知参数: $1"
      SHOW_HELP=true
      shift
      ;;
  esac
done

# 显示帮助信息
if [ "$SHOW_HELP" = true ]; then
  cat << 'HELP'
用法: bash scripts/export.sh [选项] [参数]

选项:
  --setting        导出/导入 Claude 配置 (~/.claude/settings.json)
  --memory        导出/导入知识库 (~/.claude/CLAUDE.md)
  --project        导出/导入项目会话
  --session-id     指定会话 ID
  --help          显示此帮助信息

参数:
  --session-id     会话 ID（例如：73332eff-d429-4e97-b43a-8b6235be59ff）

示例:
  # 导出所有数据（使用默认路径）
  bash scripts/export.sh --session-id <SESSION_ID>

  # 导出 Claude 配置到指定目录
  bash scripts/export.sh --setting /custom/path --session-id <SESSION_ID>

  # 导出知识库到指定目录
  bash scripts/export.sh --memory /custom/path --session-id <SESSION_ID>

  # 导出项目会话到指定目录
  bash scripts/export.sh --project /custom/path --session-id <SESSION_ID>

  # 导出所有数据到指定目录
  bash scripts/export.sh --setting /custom/path --memory /custom/path --project /custom/path --session-id <SESSION_ID>
HELP
  exit 0
fi

# 检查会话 ID
if [ -z "$SESSION_ID" ]; then
  echo "错误: 必须指定会话 ID (--session-id)"
  exit 1
fi

# 获取当前项目根目录
CURRENT_DIR="$(pwd)"
PROJECT_NAME="$(basename "$CURRENT_DIR")"

# 路径替换函数
replace_path() {
  local path="$1"
  # 将 "/" 替换为当前目录的绝对路径
  echo "${path//}"
}

# 导出 Claude 配置
export_setting() {
  local target_dir="$1"
  local src_file="~/.claude/settings.json"
  local dst_file="$target_dir/settings.json"

  echo "  [1/5] 导出 Claude 配置..."
  if [ -f "$src_file" ]; then
    mkdir -p "$target_dir"
    cp "$src_file" "$dst_file"
    echo "  ✓ 已导出到: $dst_file"
  else
    echo "  ✗ 源误: 文件不存在 ($src_file)"
  fi
}

# 导出知识库
export_memory() {
  local target_dir="$1"
  local src_file="~/.claude/CLAUDE.md"
  local dst_file="$target_dir/CLAUDE.md"

  echo "  [2/5] 导出知识库..."
  if [ -f "$src_file" ]; then
    mkdir -p "$target_dir"
    cp "$src_file" "$dst_file"
    echo "  ✓ 已导出到: $dst_file"
  else
    echo "  ✗ 源误: 文件不存在 ($src_file)"
  fi
}

# 导出项目会话
export_project() {
  local target_dir="$1"
  local session_id="$2"

  # 获取源路径（使用 pwd 自动适配）
  local src_dir="$CURRENT_DIR/.claude/projects"

  echo "  [3/5] 导出项目会话..."
  if [ -d "$src_dir" ]; then
    # 查找会话目录
    local session_dirs=($(find "$src_dir" -mindepth 1 -maxdepth 1 -type d -name "*-$session_id"))
    if [ ${#session_dirs[@]} -gt 0 ]; then
      local src_session_dir="${session_dirs[0]}"

      # 构建目标路径
      local project_name="$(basename "$CURRENT_DIR")"
      local dst_session_dir="$target_dir/.claude/projects"
      local dst_project_dir="$dst_session_dir/$project_name"

      # 创建目标目录
      mkdir -p "$dst_project_dir"

      # 复制会话数据
      cp -r "$src_session_dir/" "$dst_project_dir/"
      echo "  ✓ 已导出到: $dst_project_dir/"

      # 复制会话 JSON 文件
      if [ -f "$src_session_dir/session_context.jsonl" ]; then
        cp "$src_session_dir/session_context.jsonl" "$dst_project_dir/"
        echo "  ✓ 已导出: $dst_project_dir/session_context.jsonl"
      fi
    else
      echo "  ✗ 警告: 未找到会话目录 (*-$session_id)"
    fi
  else
    echo "  ✗ 警告: Claude 项目目录不存在 ($src_dir)"
  fi
}

# 主逻辑
echo "=== Claude 会话导出工具 ==="
echo "项目根目录: $CURRENT_DIR"
echo "会话 ID: $SESSION_ID"
echo ""

# 执行导出
if [ "$EXPORT_SETTING" = true ]; then
  export_setting "$DEFAULT_SETTING_DIR"
fi

if [ "$EXPORT_MEMORY" = true ]; then
  export_memory "$DEFAULT_MEMORY_DIR"
fi

if [ "$EXPORT_PROJECT" = true ]; then
  export_project "$SESSION_ID"
fi

# 如果没有指定任何选项，默认导出所有
if [ "$EXPORT_SETTING" = false ] && [ "$EXPORT_MEMORY" = false ] && [ "$EXPORT_PROJECT" = false ]; then
  echo "未指定选项，导出所有数据..."
  export_setting "$DEFAULT_SETTING_DIR"
  export_memory "$DEFAULT_MEMORY_DIR"
  export_project "$SESSION_ID"
fi

echo ""
echo "=== 导出完成 ==="
