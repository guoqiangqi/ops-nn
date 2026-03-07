#!/usr/bin/env python3

"""
Generate minimal AscendC project creation commands using OpGenerator.

Usage:
    python3 gen_project_v2.py <op_name> <workspace_dir> [--op-class demo]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from shutil import move

# Import from opgen_standalone
sys.path.insert(0, str(Path(__file__).parent))
from opgen_standalone import OpGenerator

DEFAULT_OP_CLASS = "demo"
ARCH_DIR = "arch35"


def normalize_op_name(op_name: str) -> str:
    name = op_name.strip()
    if name.startswith("custom_"):
        name = name[len("custom_") :]
    if name.endswith("_custom"):
        name = name[: -len("_custom")]
    return name


def normalize_op_class(op_class: str | None) -> str:
    if op_class is None:
        return DEFAULT_OP_CLASS
    normalized = op_class.strip()
    return normalized if normalized else DEFAULT_OP_CLASS


def move_host_files(project_dir: Path, custom_op_name: str) -> list[str]:
    """Move op_host/{custom_op_name}_tiling.cpp to op_host/arch35/"""
    host_dir = project_dir / "op_host"
    arch_dir = host_dir / ARCH_DIR
    arch_dir.mkdir(parents=True, exist_ok=True)

    source_file = host_dir / f"{custom_op_name}_tiling.cpp"
    target_file = arch_dir / f"{custom_op_name}_tiling.cpp"

    moved_files = []
    if source_file.exists():
        move(str(source_file), str(target_file))
        moved_files.append(f"{source_file} -> {target_file}")

    return moved_files


def move_kernel_files(project_dir: Path, custom_op_name: str) -> list[str]:
    """Move kernel .h files to arch35/ and rename .cpp to _apt.cpp"""
    kernel_dir = project_dir / "op_kernel"
    arch_dir = kernel_dir / ARCH_DIR
    arch_dir.mkdir(parents=True, exist_ok=True)

    moved_files = []

    # Move .h files
    for suffix in ["_tiling_data.h", "_tiling_key.h", ".h"]:
        source_file = kernel_dir / f"{custom_op_name}{suffix}"
        target_file = arch_dir / f"{custom_op_name}{suffix}"
        if source_file.exists():
            move(str(source_file), str(target_file))
            moved_files.append(f"{source_file} -> {target_file}")

    # Rename .cpp to _apt.cpp
    cpp_file = kernel_dir / f"{custom_op_name}.cpp"
    apt_cpp_file = kernel_dir / f"{custom_op_name}_apt.cpp"
    if cpp_file.exists():
        move(str(cpp_file), str(apt_cpp_file))
        moved_files.append(f"{cpp_file} -> {apt_cpp_file}")

    return moved_files


def update_cmakelists(project_dir: Path, custom_op_name: str) -> list[str]:
    """Update CMakeLists.txt with new settings"""
    cmakelists_path = project_dir / "CMakeLists.txt"
    
    modifications = []
    if not cmakelists_path.exists():
        return modifications
    
    content = cmakelists_path.read_text(encoding="utf-8")
    
    # Check if already modified
    if "SUPPORT_COMPUTE_UNIT" in content:
        return ["CMakeLists.txt already modified"]
    
    # Find and modify add_modules_sources line
    # Match the entire add_modules_sources call
    pattern = r'add_modules_sources\([^)]+\)'
    
    def replace_func(match):
        line = match.group(0)
        # Replace OPTYPE value
        line = re.sub(r'(OPTYPE\s+)\w+', rf'\g<1>{custom_op_name}', line)
        # Add new parameters before the closing parenthesis
        line = line[:-1] + f' COMPUTE_UNIT ${{SUPPORT_COMPUTE_UNIT}} TILING_DIR ${{SUPPORT_TILING_DIR}})' + '\n'
        return f'set(SUPPORT_COMPUTE_UNIT "ascend950")\nset(SUPPORT_TILING_DIR "{ARCH_DIR}")\n{line}'
    
    new_content = re.sub(pattern, replace_func, content, count=1)
    
    if new_content != content:
        cmakelists_path.write_text(new_content, encoding="utf-8")
        modifications.append(f"Updated {cmakelists_path}")
    
    return modifications


def ensure_op_class_cmakelists(op_class_dir: Path) -> str | None:
    """Ensure op-class directory has CMakeLists.txt, create if not exists"""
    cmakelists_path = op_class_dir / "CMakeLists.txt"
    
    if cmakelists_path.exists():
        return None
    
    content = '''set(OPTEST_NAME optest_${PKG_NAME})

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    else()
        if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/op_host/CMakeLists.txt")
            add_subdirectory(${SUB_DIR}/op_host)
        endif()
    endif()
endforeach()
'''
    
    cmakelists_path.write_text(content, encoding="utf-8")
    return str(cmakelists_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate custom operation commands.")
    parser.add_argument("op_name", type=str, help="Operator name, e.g. layer_norm_test.")
    parser.add_argument("workspace_dir", type=Path, help="Workspace directory that contains build.sh.")
    parser.add_argument(
        "--op-class",
        default=DEFAULT_OP_CLASS,
        help=f"Operator class category. Defaults to {DEFAULT_OP_CLASS}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_dir = args.workspace_dir.resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)

    op_name = normalize_op_name(args.op_name)
    op_class = normalize_op_class(args.op_class)
    custom_op_name = f"{op_name}_custom"

    warnings: list[str] = []

    result: dict[str, object] = {
        "success": True,
        "op_name": op_name,
        "custom_op_name": custom_op_name,
        "op_class": op_class,
        "workspace_dir": str(workspace_dir),
        "notes": [
            "Project generation using OpGenerator.",
            "If op_class is not provided, demo is used by default.",
        ],
        "warnings": warnings,
    }

    try:
        # Use OpGenerator to create the project
        generator = OpGenerator(
            op_type=op_class,
            op_name=custom_op_name,
            output_path=str(workspace_dir),
            template_variant="default"
        )
        generator.run()
        genop_success = True
        
        # Check and create op-class CMakeLists.txt if needed
        op_class_dir = workspace_dir / op_class
        created_cmakelists = ensure_op_class_cmakelists(op_class_dir)
        if created_cmakelists:
            result["op_class_cmakelists_created"] = created_cmakelists
    except Exception as e:
        genop_success = False
        result["success"] = False
        warnings.append(f"OpGenerator failed: {str(e)}")

    # Perform file operations if genop succeeded
    if genop_success:
        project_dir = workspace_dir / op_class / custom_op_name

        if project_dir.exists():
            file_operations = {
                "host_files_moved": move_host_files(project_dir, custom_op_name),
                "kernel_files_moved": move_kernel_files(project_dir, custom_op_name),
                "cmakelists_modified": update_cmakelists(project_dir, custom_op_name)
            }
            result["file_operations"] = file_operations
        else:
            warnings.append(f"Project directory not found: {project_dir}")

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
