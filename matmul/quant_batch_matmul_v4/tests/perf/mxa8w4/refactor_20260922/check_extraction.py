"""Audit moved function bodies after removing comments, owner qualification and local views."""
import json,re
from pathlib import Path
R=Path(__file__).parent;D=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35');stem='quant_batch_matmul_v4_weight_quant_mx_swat_tiling_'
def functions(text,cls):
 matches=list(re.finditer(r'^.*'+cls+r'::(\w+)\(',text,re.M));out={}
 for i,m in enumerate(matches):
  end=matches[i+1].start() if i+1<len(matches) else text.rindex('} // namespace optiling')
  f=text[m.start():end];out[m[1]]=f[f.index('\n{'):]
 return out
old=functions((R/'baseline'/(stem+'solver.cpp')).read_text(),'WeightQuantMxSwatTilingSolver')
new=functions((D/(stem+'helper.cpp')).read_text(),'WeightQuantMxSwatTilingHelper')
def normalize(text):
 literals=re.findall(r'"(?:[^"\\]|\\.)*"',text)
 text=re.sub(r'"(?:[^"\\]|\\.)*"',lambda m:'STRING_LITERAL',text)
 aliases=re.findall(r'^\s*(?:const )?auto& (\w+) = solver_\.(\w+);$',text,re.M)
 text=re.sub(r'^\s*(?:const )?auto& \w+ = solver_\.\w+;$','',text,flags=re.M)
 for local,member in aliases:text=re.sub(r'\b'+local+r'\b',member,text)
 text=text.replace('solver_.','')
 text=re.sub(r'//[^\n]*','',text);text=re.sub(r'/\*.*?\*/','',text,flags=re.S)
 return re.sub(r'\s+','',text)+json.dumps(literals)
results={n:normalize(s)==normalize(old[n]) for n,s in new.items() if n!='SelectTiling'}
assert all(results.values()),results
(R/'extraction_audit.json').write_text(json.dumps(dict(moved_functions=len(results),normalized_bodies_identical=results),indent=2)+'\n');print(results)
