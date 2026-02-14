#!/bin/bash
# Claude 会话导入脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 默认值
DEFAULT_SESSION_ID=""
DEFAULT_SETTING_DIR="$(pwd)"
DEFAULT_MEMORY_DIR="$(pwd)"
DEFAULT_PROJECT_DIR="$(pwd)"

# 显示帮助信息
show_help() {
  cat << 'HELP'
用法: bash scripts/import.sh [选项] [参数]

选项:
  --setting DIR      Claude 配置目录（默认: 当前目录）
  --memory DIR       项目知识库目录（默认: 当前目录）
  --project DIR      项目目录（默认: 当前目录）
  --session-id ID    会话 ID（必须）
  --help              显示帮助信息

参数:
  DIR                目标目录路径

功能:
  导入 Claude 配置、项目知识库、会话上下文

示例:
  # 导入所有数据（使用默认路径）
  bash scripts/import.sh --session-id <SESSION_ID>

  # 导入 Claude 配置到指定目录
  bash scripts/import.sh --setting /custom/path --session-id <SESSION_ID>

  # 导入项目知识库到指定目录
  bash scripts/import.sh --memory /custom/path --session-id <SESSION_ID>

  # 导入所有数据到指定目录
  bash scripts/import.sh --setting /custom/path --memory /custom/path --session-id <SESSION_ID>
HELP
}

# 解析参数
SHOW_HELP=false
SETTING_DIR=""
MEMORY_DIR=""
PROJECT_DIR=""
SESSION_ID=""

while [[$# -gt 0]]; do
  case "$1" in
    --setting)
      SETTING_DIR="$2"
      shift 2
      ;;
    --memory)
      MEMORY_DIR="$2"
      shift 2
      ;;
    --project)
      PROJECT_DIR="$2"
      shift 2
      ;;
    --session-id)
      SESSION_ID="$2"
      shift 2
      ;;
    --help)
      SHOW_HELP=true
      shift
      ;;
    *)
      echo "未知参数: $1"
      show_help
      exit 1
      ;;
  esac
done

# 显示帮助
if [ "$SHOW_HELP" = true ]; then
  show_help
  exit 0
fi

# 检查会话 ID
if [ -z "$SESSION_ID" ]; then
  echo "错误: 必须指定会话 ID (--session-id)"
  show_help
  exit 1
fi

# 设置默认值
if [ -z "$SETTING_DIR" ]; then
  SETTING_DIR="$DEFAULT_SETTING_DIR"
fi

if [ -z "$MEMORY_DIR" ]; then
  MEMORY_DIR="$DEFAULT_MEMORY_DIR"
fi

if [ -z "$PROJECT_DIR" ]; then
  PROJECT_DIR="$DEFAULT_PROJECT_DIR"
fi

echo "=== Claude 会话导入工具 ==="
echo "配置目录: $PROJECT_ROOT"
echo ""
echo "指定路径:"
echo "  Claude 配置: $SETTING_DIR"
echo "  项目知识库: $MEMORY_DIR"
echo "  项目目录: $PROJECT_DIR"
echo "  会话 ID: $SESSION_ID"
echo ""

# 导入 Claude 配置
echo "[1/4] 导入 Claude 配置..."
SETTING_FILE="settings.json"
SRC_FILE="$SETTING_DIR/$SETTING_FILE"
DST_FILE="$PROJECT_ROOT/settings/$SETTING_FILE"

if [ -f "$SRC_FILE" ]; then
  # 备份现有配置
  if [ -f "$DST_FILE" ]; then
    BACKUP_FILE="$DST_FILE.backup.$(date +%Y%m%d_%H%M%S)"
    cp "$DST_FILE" "$BACKUP_FILE"
    echo "  现有配置已备份到: $BACKUP_FILE"
  fi

  mkdir -p "$PROJECT_ROOT/settings"
  cp "$SRC_FILE" "$DST_FILE"
  echo "  ✓ Claude 配置已导入"
else
  echo "  ✗ 错误: 配置文件不存在 ($SRC_FILE)"
fi

# 导入项目知识库
echo "[2/4] 导入项目知识库..."
MEMORY_FILE="CLAUDE.md"
SRC_FILE="$MEMORY_DIR/$MEMORY_FILE"
DST_FILE="$PROJECT_ROOT/$MEMORY_FILE"

if [ -f "$SRC_FILE" ]; then
  # 备份现有知识库
  if [ -f "$DST_FILE" ]; then
    BACKUP_FILE="$DST_FILE.backup.$(date +%Y%m%d_%H%M%S)"
    cp "$DST_FILE" "$BACKUP_FILE"
    echo "  现有知识库已备份到: $BACKUP_FILE"
  fi

  cp "$SRC_FILE" "$DST_FILE"
  echo "  ✓ 项目知识库已导入"
else
  echo "  ✗ 错误: 知识库文件不存在 ($SRC_FILE)"
fi

# 导入会话上下文
echo "[3/4] 导入会话上下文..."
MEMORY_FILE="session_context.jsonl"
SESSION_DIR="$PROJECT_ROOT/memory/$SESSION_ID"

if [ -d "$SESSION_DIR" ]; then
  mkdir -p "$SESSION_DIR"
fi

SRC_FILE="$MEMORY_DIR/$MEMORY_FILE"
DST_FILE="$SESSION_DIR/$MEMORY_FILE"

if [ -f "$SRC_FILE" ]; then
  cp "$SRC_FILE" "$DST_FILE"
  echo "  ✓ 会话上下文已导入"
else
  echo "  ✗ 错误: 会话文件不存在 ($SRC_FILE)"
fi

echo ""
echo "=== 导入完成 ==="
echo ""
echo "⚠️  重要提示:"
echo "1. 重启 Claude Code 客户端以加载新数据"
echo "2. 如果导入了包含 API token 的配置，请确认 token 有效性"
