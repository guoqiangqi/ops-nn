"""Create a sortable DT comparison workbook from archived summaries."""
import json,sys
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill
from openpyxl.formatting.rule import CellIsRule
root=Path(sys.argv[1]);w=Workbook();w.remove(w.active)
for suite in ['focus','full','extended']:
 x=json.loads((root/suite/'summary.json').read_text());s=w.create_sheet(suite)
 fields=['tag','m','k','n','dtype','cmct_us','candidate_us','delta_us','latency_change_pct']
 s.append(fields)
 for r in x['cases']:s.append([r.get(f) for f in fields])
 s.freeze_panes='F2';s.auto_filter.ref=s.dimensions
 for c in s[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='24476A')
 for col in 'ABCDEF':s.column_dimensions[col].width=16
 for col in 'GHI':s.column_dimensions[col].width=24
 for row in s.iter_rows(min_row=2,min_col=6):
  for c in row:c.number_format='0.000'
 s.conditional_formatting.add(f'H2:I{s.max_row}',CellIsRule(operator='greaterThan',formula=['0'],fill=PatternFill('solid',fgColor='FCE4D6')))
notes=w.create_sheet('protocol');notes.append(['说明','内容'])
for a,b in [('设备','Ascend950DT_9582'),('源码','ops-nn 1f85125f5; ops-tensor 849e9301578a01d0d32b06aea4970092472a2198'),('CMCT','PR 10319 rollback prebuilt package'),('计时','单位 µs；每次300个设备Task；不含Python/host耗时'),('差值','v4 - (前CMCT + 后CMCT)/2；负数表示加速'),('focus','七例保持驻留，三轮夹测均值'),('full','原始583例分13批，批次驻留，一轮夹测'),('extended','24例分别测量，一轮整套CMCT/v4/CMCT夹测'),('注意','不同测试上下文独立统计；原始任务与SHA256见相邻目录')]:notes.append([a,b])
notes.column_dimensions['A'].width=20;notes.column_dimensions['B'].width=100
w.save(root/'mxa8w4_950DT_comparison.xlsx')
