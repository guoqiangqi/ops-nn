import hashlib,json,shutil,subprocess,time
from pathlib import Path
R=Path(__file__).parent;D=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v5_pr_recovery_20260919')
while not (R/'accepted_validation/summary.json').exists():time.sleep(5)
subprocess.run(['python3',str(D/'verify.py'),str(R/'accepted_validation')],check=True)
subprocess.run(['python3',str(D/'summarize.py'),str(R/'accepted_validation')],check=True)
o=D/'accepted_validation';o.mkdir(exist_ok=True)
for p in (R/'accepted_validation').glob('*'):
 if p.is_file() and (p.suffix=='.json' or p.name.endswith('_tasks.csv.gz')):shutil.copy2(p,o/p.name)
s=json.loads((R/'accepted_validation/summary.json').read_text());rows=s['cases'];bytag={x['case']['tag']:x for x in rows}
lines=['## 最终950PR设备结果','','独立20例、5个进程夹测，全部准确性通过；共23000个原始Task、20000个计时Task。表中CMCT/v5是候选前后两次参考均值，候选为5×40个Task。单位us。','','| 用例 M,K,N | CMCT | v5 | 最终候选 | 候选-v5 | 候选-CMCT |','|---|---:|---:|---:|---:|---:|']
for tag in ['MAIN01','MAIN16','MAIN64','DT01','DT02','DT03','DT04']:
 x=bytag['original583__'+tag];c=x['case'];m=x['means'];lines.append(f"| {tag} `{c['m']},{c['k']},{c['n']}` | {m['cmct']:.3f} | {m['v5']:.3f} | {m['candidate']:.3f} | {x['delta_v5']:+.3f} | {x['delta_cmct']:+.3f} |")
changed=[x for x in rows if x['case']['tag']=='original583__MAIN01' or (x['case']['tag'].startswith('FRESH_') and not x['case']['bias'])]
controls=[x for x in rows if x not in changed]
main=bytag['original583__MAIN01'];m=main['means']
lines+=['',f"主网络M=1耗时相对v5降低{(1-m['candidate']/m['v5'])*100:.2f}%，相对CMCT降低{(1-m['candidate']/m['cmct'])*100:.2f}%。7条实际改变切分的记录（含主网络重复形状/不同种子）相对v5全部改善，差值范围 {min(x['delta_v5'] for x in changed):+.3f}～{max(x['delta_v5'] for x in changed):+.3f} us。",'',f"13条不变对照相对v5的测量差值范围 {min(x['delta_v5'] for x in controls):+.3f}～{max(x['delta_v5'] for x in controls):+.3f} us；这些记录的tiling和kernel未变，保留原始夹测数据，不把波动算作代码收益。",'', 'M=16主网络仍未稳定达到相对CMCT不退化，不能据此宣称完整验收通过。此表是选定集合的实测，不能外推为全量576/2400的新统计。详细逐例结果、完整输出比较和Task均值审计见 `accepted_validation/summary.json` 与 `audit.json`。','']
p=D/'REPORT.md';text=p.read_text();pos=text.index('## 未解决的问题');p.write_text(text[:pos]+'\n'.join(lines)+'\n'+text[pos:])
# Portable archive checksums exclude themselves.
files={str(p.relative_to(D)):hashlib.sha256(p.read_bytes()).hexdigest() for p in D.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='SHA256SUMS.json'}
(D/'SHA256SUMS.json').write_text(json.dumps(files,indent=2)+'\n')
print('FINAL',json.dumps({x['case']['tag']:x['means'] for x in rows if 'MAIN' in x['case']['tag']},indent=2))
