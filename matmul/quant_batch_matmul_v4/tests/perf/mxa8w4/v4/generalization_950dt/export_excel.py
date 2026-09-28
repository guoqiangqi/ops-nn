#!/usr/bin/env python3
"""Export the verified CSV summaries as a filterable workbook (requires openpyxl)."""
import argparse
import csv
from pathlib import Path
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

p=argparse.ArgumentParser();p.add_argument('--analysis',type=Path,required=True);a=p.parse_args()
wb=Workbook();wb.remove(wb.active)
for filename,title in [('group_summary','8 Bias Groups'),('dtype_layout_groups','8 Dtype Groups'),('comparison','2400 Cases'),('matched_variants','Matched Shapes'),('cuts_summary','Slices')]:
    with (a.analysis/f'{filename}.csv').open() as f:rows=list(csv.reader(f))
    ws=wb.create_sheet(title)
    ws.append(rows[0])
    for row in rows[1:]:
        typed=[]
        for name,value in zip(rows[0],row):
            if name.endswith('sha256'):typed.append(value);continue
            if value in ['True','False']:typed.append(value=='True');continue
            try:typed.append(int(value))
            except ValueError:
                try:typed.append(float(value))
                except ValueError:typed.append(value)
        ws.append(typed)
    ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
    for cell in ws[1]:
        cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='234E70')
    for i,name in enumerate(rows[0],1):
        letter=get_column_letter(i)
        ws.column_dimensions[letter].width=min(42,max(14,len(name)+2))
        if name.endswith(('_us','_pct')):
            for col in ws.iter_cols(min_col=i,max_col=i,min_row=2):
                for cell in col:cell.number_format='0.000'
        if name in ['change_pct','delta_us','mean_latency_change_pct']:
            limit=max(abs(float(ws.cell(row=r,column=i).value)) for r in range(2,ws.max_row+1)) or 1
            ws.conditional_formatting.add(f'{letter}2:{letter}{ws.max_row}',ColorScaleRule(
                start_type='num',start_value=-limit,start_color='63BE7B',mid_type='num',mid_value=0,mid_color='FFFFFF',
                end_type='num',end_value=limit,end_color='F8696B'))
output=a.analysis/'mxa8w4_950DT_generalization_2400.xlsx'
wb.save(output);print(output)
