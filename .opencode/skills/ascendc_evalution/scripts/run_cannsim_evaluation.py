#!/usr/bin/env python3
"""
AscendC 算子 cannsim 评估工具

用于通过 cannsim 模拟器评估自定义算子的正确性。

命令行用法:
    python run_cannsim_evaluation.py <op_name>

示例:
    python run_cannsim_evaluation.py Add
    python run_cannsim_evaluation.py MyCustomOperator

工作流程:
    1. 在工作目录生成 run_evaluation.sh 脚本
    2. 使用 cannsim record -s Ascend950 --gen-report 执行脚本
    3. 等待程序结束
    4. 查找并打印最新的 cannsim.log 文件路径

目录结构:
    output/<op_name>/
        run_evaluation.sh              # 生成的执行脚本
        cannsim_{时间}_run_evaluation.sh/  # cannsim 生成的目录
            cannsim.log                # 日志文件
"""

import os
import sys
import stat
import subprocess
import logging
import argparse
from pathlib import Path
from typing import Optional


def generate_run_script(cur_dir : Path, work_dir: Path, op_name: str) -> Path:
    """
    生成 run_evaluation.sh 脚本文件。

    Args:
        work_dir: 工作目录
        op_name: 算子名称

    Returns:
        生成的脚本文件路径
    """
    script_path = work_dir / "run_evaluation.sh"

    # 脚本内容：调用 evaluate.py
    # 获取当前 Python 解释器的绝对路径
    python_executable = sys.executable
    script_content = f"""#!/bin/bash
# Auto-generated evaluation script for {op_name}
{python_executable} {cur_dir}/.opencode/skills/ascendc_evalution/scripts/evaluate.py {op_name}
"""

    # 写入脚本
    script_path.write_text(script_content, encoding='utf-8')

    # 添加可执行权限
    script_path.chmod(script_path.stat().st_mode | stat.S_IEXEC)

    logging.info(f"Generated run script: {script_path}")
    return script_path


def run_cannsim(script_path: Path, timeout: int = 300) -> bool:
    """
    使用 cannsim 执行评估脚本。如果执行时间超过5分钟则强制杀死进程。

    Args:
        script_path: 要执行的脚本路径
        timeout: 超时时间（秒），默认300秒（5分钟）

    Returns:
        bool: 如果超时返回 False，正常完成返回 True
    """
    work_dir = script_path.parent
    process = None
    is_timeout = False

    try:
        logging.info(f"Starting cannsim record for {script_path.name}")

        # 使用 Popen 启动进程以便后续可以杀死
        process = subprocess.Popen(
            ['cannsim', 'record', '-s', 'Ascend950', '--gen-report', f'./{script_path.name}'],
            cwd=str(work_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        # 等待进程完成，设置超时
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            logging.info("Cannsim execution completed")
        except subprocess.TimeoutExpired:
            logging.warning(f"Cannsim execution timeout (exceeded {timeout}s), killing process...")
            process.kill()
            process.wait()
            logging.warning("Cannsim process killed")
            is_timeout = True

    except FileNotFoundError:
        logging.warning("Cannsim command not found")
    except Exception as e:
        logging.warning(f"Cannsim execution error: {str(e)}")
    finally:
        # 确保进程被清理
        if process is not None and process.poll() is None:
            try:
                process.kill()
                process.wait()
            except:
                pass

    return not is_timeout


def find_latest_cannsim_log(work_dir: Path) -> Optional[Path]:
    """
    查找最新的 cannsim.log 文件路径。

    Args:
        work_dir: 工作目录

    Returns:
        最新的 cannsim.log 文件路径，如果没有则返回 None
    """
    cannsim_dirs = [
        d for d in work_dir.iterdir()
        if d.is_dir() and d.name.startswith('cannsim_') and 'run_evaluation.sh' in d.name
    ]

    if not cannsim_dirs:
        return None

    # 按修改时间排序，取最新的
    latest_dir = max(cannsim_dirs, key=lambda d: d.stat().st_mtime)
    log_path = latest_dir / "cannsim.log"

    if log_path.exists():
        return log_path
    return None


def run_cannsim_evaluation(op_name: str) -> None:
    """
    使用 cannsim 评估算子。

    Args:
        op_name: 算子名称
    """
    cur_dir = Path(os.getcwd())
    work_dir = Path("output").joinpath(op_name).resolve()

    if not work_dir.exists():
        print(f"[ERROR] Working directory not found: {work_dir}")
        return

    print("=" * 62)
    print("====              Starting cannsim evaluation             ====")
    print("=" * 62)

    # 1. 生成 run_evaluation.sh 脚本
    try:
        script_path = generate_run_script(cur_dir, work_dir, op_name)
    except Exception as e:
        print(f"[ERROR] Failed to generate run script: {str(e)}")
        return

    # 2. 使用 cannsim 执行
    completed_normally = run_cannsim(script_path)

    print("=" * 62)
    # 3. 如果超时，打印超时信息；否则查找并打印日志路径
    if not completed_normally:
        print("Runing timeout, maybe caused by operator sync problem.")
    else:
        log_path = find_latest_cannsim_log(work_dir)
        if log_path:
            print(f"CANNSIM_LOG_PATH: {log_path}")
        else:
            print("CANNSIM_LOG_PATH: not found")
    print("=" * 62)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
    parser = argparse.ArgumentParser(description="Evaluate AscendC custom operator using cannsim")
    parser.add_argument("op_name", type=str, help="Operator name")

    args = parser.parse_args()
    run_cannsim_evaluation(args.op_name)
