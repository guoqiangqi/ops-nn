#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Excel 转 Markdown 表格脚本（通用版本）
支持将任意 Excel 文件转换为 Markdown 表格
"""

import pandas as pd
import os
import sys


def excel_to_file(excel_path, output_path=None, sheet_name=0):
    """
    将Excel文件转换为Markdown表格
    
    Args:
        excel_path: Excel文件路径
        output_path: 输出Markdown文件路径（可选）
        sheet_name: 工作表名称或索引（默认为第一个工作表）
    """
    # 读取Excel文件
    try:
        df = pd.read_excel(excel_path, sheet_name=sheet_name)
    except Exception as e:
        print(f"读取Excel文件失败: {e}")
        return False
    
    # 检查是否有数据
    if df.empty:
        print("警告: Excel文件为空，尝试读取原始数据...")
        # 尝试不读取表头
        try:
            df = pd.read_excel(excel_path, sheet_name=sheet_name, header=None)
            if df.empty:
                print("警告: Excel文件确实为空")
                return False
        except Exception as e:
            print(f"尝试读取原始数据失败: {e}")
            return False
    
    # 清理列名（去除Unnamed列）
    if df.columns.dtype == 'object':
        df = df.loc[:, ~df.columns.str.contains('^Unnamed', case=False, regex=True)]
    
    # 再次检查清理后是否有数据
    if df.empty:
        print("警告: 清理后Excel文件为空")
        return False
    
    # 过滤掉全为NaN的行
    df = df.dropna(how='all')
    
    # 过滤掉全为NaN的列
    df = df.loc[:, df.notna().any()]
    
    # 再次检查
    if df.empty:
        print("警告: 过滤后Excel文件为空")
        return False
    

    
    # 生成Markdown表格
    markdown_content = "| " + " | ".join(df.columns.astype(str)) + " |\n"
    markdown_content += "|" + "|".join(["---"] * len(df.columns)) + "|\n"
    
    # 添加数据行
    for _, row in df.iterrows():
        markdown_content += "| " + " | ".join([str(x) if pd.notna(x) else '' for x in row]) + " |\n"
    
    # 设置输出文件路径
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(excel_path))[0]
        output_path = os.path.join(os.path.dirname(excel_path), f"{base_name}.md")
    
    # 写入文件
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print(f"成功转换 {len(df)} 行数据")
    print(f"列数: {len(df.columns)}")
    print(f"列名: {', '.join(df.columns.astype(str))}")
    print(f"输出文件: {output_path}")
    
    return True


if __name__ == '__main__':
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法: python3 excel_to_markdown_general.py <excel文件路径> [输出文件路径] [工作表名称/索引]")
        print("示例: python3 excel_to_markdown_general.py book1.xlsx")
        print("示例: python3 excel_to_markdown_general.py book1.xlsx output.md")
        print("示例: python3 excel_to_markdown_general.py book1.xlsx output.md Sheet1")
        sys.exit(1)
    
    excel_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    sheet_name = sys.argv[3] if len(sys.argv) > 3 else 0
    
    # 检查Excel文件是否存在
    if not os.path.exists(excel_path):
        print(f"错误: 找不到Excel文件 {excel_path}")
        sys.exit(1)
    
    # 执行转换
    if not excel_to_file(excel_path, output_path, sheet_name):
        sys.exit(1)
